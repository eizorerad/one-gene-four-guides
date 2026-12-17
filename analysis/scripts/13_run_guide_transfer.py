"""Execute the fixed 1/2/3-guide transfer experiment in an active Slurm allocation."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from ogfg.common_direction import Settings, prepare_data
from ogfg.guide_transfer import run_target, summaries
from ogfg.io import load_yaml
from ogfg.manifest import git_info, sha256_file
from ogfg.layout import verify_inputs


def write_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def save_table(path, frame):
    frame.to_csv(path, index=False, compression={'method': 'gzip', 'mtime': 0} if path.suffix == '.gz' else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('config/guide_transfer_v1.yml'))
    args = parser.parse_args()
    job_id = os.environ.get('SLURM_JOB_ID')
    if not job_id or 'JobState=RUNNING' not in subprocess.check_output(['scontrol', 'show', 'job', '-o', job_id], text=True):
        raise RuntimeError('Run inside a valid Slurm allocation.')
    started, t0 = datetime.now(timezone.utc), time.monotonic()
    spec = load_yaml(ROOT / args.config)
    previous = ROOT / spec['previous_run']
    old = json.loads((previous / 'manifest.json').read_text())
    assert old['status'] == 'completed'
    assert sha256_file(previous / 'manifest.json') == (previous / 'manifest.json.sha256').read_text().split()[0]
    cfg = Settings(**old['parameters'])
    assert (spec['budget'], spec['reference'], spec['splits'], spec['repeats'], spec['source_guides']) == (60, 60, 20, 100, [1, 2, 3])
    assert (cfg.construction, cfg.reference, cfg.splits, cfg.repeats) == (60, 60, 20, 100)
    assert old['targets'] == sorted(load_yaml(ROOT / 'config/cohort.yml')['genes'])
    inputs = dict(old['inputs_after'])
    for target in old['targets']:
        for name in ['cell_index.csv', 'split_orders.npz', 'observed_partitions.csv']:
            relative = str((previous / target / name).relative_to(ROOT))
            inputs[relative] = old['outputs'][relative]
    sources = [str(args.config), spec['protocol'], spec['decision'], 'src/ogfg/guide_transfer.py',
               'scripts/13_run_guide_transfer.py', 'tests/test_guide_transfer.py',
               'src/ogfg/layout.py', 'docs/layout_migration_v1.json']
    for relative in [*sources, str((previous / 'manifest.json').relative_to(ROOT))]:
        inputs[relative] = sha256_file(ROOT / relative)
    inputs, historical_runner_transitions = verify_inputs(ROOT, inputs)
    git = git_info()
    for relative in sources:
        committed = subprocess.check_output(['git', 'show', git['commit'] + ':./' + relative], cwd=ROOT)
        assert committed == (ROOT / relative).read_bytes(), f'Commit source first: {relative}'
    run_id = started.strftime('%Y%m%dT%H%M%SZ') + '_guide_transfer_v1'
    out = ROOT / 'results/runs' / run_id
    out.mkdir(parents=True, exist_ok=False)
    versions = {p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'scipy', 'pyyaml']}
    record = dict(run_id=run_id, analysis=spec['analysis_id'], status='running', git=git,
        command=[sys.executable, *sys.argv], config=str(args.config), parameters=spec,
        preprocessing_parameters=old['parameters'], targets=old['targets'], previous_run=old['run_id'],
        inputs_before=inputs, inputs_after=None, historical_runner_transitions=historical_runner_transitions, outputs={}, completed_targets=[], started_utc=started.isoformat(),
        environment=dict(python=sys.version, packages=versions, lock_sha256=sha256_file(ROOT / 'envs/lock-2026-09-08.txt')),
        resources=dict(cluster='MBZUAI', slurm_job_id=job_id, node=socket.gethostname(),
            cpus=os.environ.get('SLURM_CPUS_PER_TASK'), memory_mb=os.environ.get('SLURM_MEM_PER_NODE'),
            wall_seconds=spec['limits']['wall_seconds'], numerical_threads={k: os.environ.get(k) for k in
                ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']}),
        interpretation='Conditional descriptive transfer within one capture; ranges are not biological confidence intervals')
    write_json(out / 'manifest.json', record)
    def interrupted(signum, frame):
        raise TimeoutError(f'Guide transfer interrupted by signal {signum}.')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGALRM, interrupted)
    signal.setitimer(signal.ITIMER_REAL, max(1, spec['limits']['wall_seconds'] - 15 - (time.monotonic() - t0)))
    print(f'RUN {out}; commit {git["commit"]}; Slurm {job_id}', flush=True)
    try:
        data, _, audit = prepare_data(ROOT, old['targets'], cfg)
        write_json(out / 'data_audit.json', audit)
        all_repeated, all_combos, all_diagnostics, all_bridges = [], [], [], []
        for target, d in data.items():
            result = run_target(d, cfg, previous / target)
            folder = out / target
            folder.mkdir()
            for name, table in result.items():
                table.insert(0, 'target', target)
                save_table(folder / (name + ('.csv.gz' if name == 'partitions' else '.csv')), table)
            all_repeated.append(result['partitions'])
            all_combos.append(result['combination_summary'])
            all_diagnostics.append(result['decomposition'])
            all_bridges.append(result['panel_bridge'])
            record['completed_targets'].append(target)
            write_json(out / 'manifest.json', record)
            print(f'{target}: 24,000 arm means from 56,000 source/reference comparisons; bridge passed', flush=True)
        repeated = pd.concat(all_repeated, ignore_index=True)
        heldout, target_split, summary = summaries(repeated)
        for name, table in [('heldout_split', heldout), ('target_split', target_split), ('summary', summary),
                            ('combination_summary', pd.concat(all_combos)), ('decomposition', pd.concat(all_diagnostics)),
                            ('panel_bridge', pd.concat(all_bridges))]:
            save_table(out / (name + '.csv'), table)
        after = {p: sha256_file(ROOT / p) for p in inputs}
        record['inputs_after'] = after
        assert after == inputs, 'Inputs changed during execution.'
        for path in sorted(out.rglob('*')):
            if not path.is_file() or path.name == 'manifest.json':
                continue
            assert path.stat().st_size < spec['limits']['max_tracked_file_bytes'], f'Oversized result: {path}'
            digest = sha256_file(path)
            record['outputs'][str(path.relative_to(ROOT))] = digest
            path.with_name(path.name + '.sha256').write_text(digest + '  ' + path.name + '\n')
        record.update(status='completed', finished_utc=datetime.now(timezone.utc).isoformat(),
            elapsed_seconds=time.monotonic() - t0, comparisons=896000, arm_repeat_rows=len(repeated),
            heldout_cases=64, panel_bridge_max_error=float(pd.concat(all_bridges).maximum_absolute_error.max()))
        write_json(out / 'manifest.json', record)
        (out / 'manifest.json.sha256').write_text(sha256_file(out / 'manifest.json') + '  manifest.json\n')
        audit_record = dict(schema_version=1, claim_id='GUIDE_TRANSFER_V1',
            repository=dict(commit=git['commit'], dirty=git['dirty']),
            command='env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 timeout --signal=TERM --kill-after=10s 1200s ' + sys.executable + ' scripts/13_run_guide_transfer.py',
            environment=dict(software=[dict(name=p, version=v) for p, v in versions.items()], hardware=f'MBZUAI {job_id}, {socket.gethostname()}, 8 CPUs/32 GiB allocation, one numerical thread, no GPU'),
            mathematics=dict(assertion_tested='Equal-total-cell-budget transfer using all 1/2/3 source-guide designs, with held-out heterogeneity',
                coefficient_domain='float64 means and metrics from existing float32 programme scores',
                conventions='60 total source cells, 60 held-out reference cells; equal design/role weights; k minus k1',
                inputs=list(inputs), bounds=dict(targets=16, splits=20, repeats=100, comparisons=896000, wall_seconds=1200),
                non_claims=['No independent biological replication or confidence interval', 'No optimal guide selection', 'No biological bias or causal mechanism established']),
            randomness=dict(used=True, generator='NumPy PCG64 SeedSequence branch 5002; prior saved 5001/6001 split orders', seed=cfg.seed),
            run=dict(started_at=started.isoformat(), runtime_seconds=record['elapsed_seconds'], exit_status=0),
            outputs=[dict(path=p, sha256=h) for p, h in record['outputs'].items()],
            checks=['Fixed total budget and held-out exclusion', 'All guide IDs and split permutations checked', 'Complete panel k1/yardstick bridge within 1e-10', 'Exact toy finite-population MSE enumeration', 'Inputs unchanged before/after'],
            result=f'Completed 896000 comparisons; bridge maximum error {record["panel_bridge_max_error"]}',
            residual_risks=['Single capture and overlapping resamples', 'Noisy directions and correlated programmes', 'Prior target inspection', 'Conditional empirical decomposition is not biological bias', 'Legacy v1 schema does not enforce caps; project runner records timeout and input freshness'])
        write_json(out / 'computation_manifest.json', audit_record)
        (out / 'computation_manifest.json.sha256').write_text(sha256_file(out / 'computation_manifest.json') + '  computation_manifest.json\n')
        with (ROOT / 'results/RUNS.md').open('a') as handle:
            handle.write(f'- [{run_id}](runs/{run_id}/manifest.json): fixed 60-cell budget across 1/2/3 guides, all 16 targets and 64 held-out cases; source `{git["commit"][:7]}`.\n')
        print(f'COMPLETED {out}; {record["elapsed_seconds"]:.1f} seconds', flush=True)
    except BaseException as error:
        record.update(status='failed', finished_utc=datetime.now(timezone.utc).isoformat(),
            failure=dict(type=type(error).__name__, message=str(error), traceback=traceback.format_exc()))
        write_json(out / 'manifest.json', record)
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    main()
