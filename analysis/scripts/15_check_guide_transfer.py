"""Reconstruct every budgeted transfer from saved cell IDs and direct pooled rows.

Does not import the transfer module, its metrics, pooling or decomposition.
Shared preprocessing was checked against the preceding notebook panel.
"""
import argparse
from datetime import datetime, timezone
from itertools import combinations
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd
from scipy.spatial.distance import cosine, euclidean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from ogfg.common_direction import Settings, prepare_data
from ogfg.manifest import git_info, sha256_file
from ogfg.layout import verify_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    job_id = os.environ.get('SLURM_JOB_ID')
    if not job_id or 'JobState=RUNNING' not in subprocess.check_output(['scontrol', 'show', 'job', '-o', job_id], text=True):
        raise RuntimeError('Run in an active Slurm allocation.')
    run = (ROOT / args.run).resolve()
    manifest = json.loads((run / 'manifest.json').read_text())
    assert manifest['status'] == 'completed'
    assert sha256_file(run / 'manifest.json') == (run / 'manifest.json.sha256').read_text().split()[0]
    inputs = {**manifest['inputs_after'], **manifest['outputs']}
    inputs[str((run / 'manifest.json').relative_to(ROOT))] = sha256_file(run / 'manifest.json')
    inputs[str(Path(__file__).relative_to(ROOT))] = sha256_file(Path(__file__))
    inputs, historical_runner_transitions = verify_inputs(ROOT, inputs)
    git = git_info()
    assert subprocess.check_output(['git', 'show', git['commit'] + ':./scripts/15_check_guide_transfer.py'], cwd=ROOT) == Path(__file__).read_bytes()
    started, t0 = datetime.now(timezone.utc), time.monotonic()
    run_id = started.strftime('%Y%m%dT%H%M%SZ') + '_guide_transfer_check'
    out = ROOT / 'results/runs' / run_id
    out.mkdir(parents=True, exist_ok=False)
    record = dict(run_id=run_id, status='running', analysis='guide_transfer_independent_check', git=git,
        command=[sys.executable, *sys.argv], analysis_run=run.name, analysis_manifest_sha256=sha256_file(run / 'manifest.json'),
        inputs=inputs, historical_runner_transitions=historical_runner_transitions, outputs={}, started_utc=started.isoformat(), slurm_job_id=job_id, node=socket.gethostname(),
        checker_sha256=sha256_file(Path(__file__)), environment=manifest['environment'], resources=manifest['resources'])
    def write_record():
        (out / 'manifest.json').write_text(json.dumps(record, indent=2) + '\n')
    write_record()
    def interrupted(signum, frame):
        raise TimeoutError(f'Transfer verification interrupted by signal {signum}.')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGALRM, interrupted)
    signal.setitimer(signal.ITIMER_REAL, 1185)
    try:
        cfg = Settings(**manifest['preprocessing_parameters'])
        data, _, _ = prepare_data(ROOT, manifest['targets'], cfg)
        previous = ROOT / 'results/runs' / manifest['previous_run']
        columns = ['cosine', 'mse', 'rmse', 'query_norm', 'reference_norm', 'same_cosine', 'same_mse', 'same_rmse', 'excess_cosine']
        def metrics(q, b, same):
            return np.array([[cosine(x, y), euclidean(x, y)**2 / len(x), euclidean(x, y) / np.sqrt(len(x)),
                              euclidean(x, np.zeros_like(x)), euclidean(y, np.zeros_like(y)),
                              cosine(z, y), euclidean(z, y)**2 / len(z), euclidean(z, y) / np.sqrt(len(z)),
                              cosine(x, y) - cosine(z, y)] for x, y, z in zip(q, b, same)])
        rows = []
        for target, d in data.items():
            labels = ['g1', 'g2', 'g3', 'g4']
            identities = pd.read_csv(previous / target / 'cell_index.csv')
            ordered = []
            for i, label in enumerate(labels):
                saved = identities.loc[identities.guide == label].sort_values('position_in_source')
                positions = pd.Index(d['cells'][i]).get_indexer(saved.cell)
                assert (positions >= 0).all() and len(np.unique(positions)) == len(d['groups'][i])
                ordered.append(d['groups'][i][positions])
            permutations = []
            for i, g in enumerate(ordered):
                size = len(g) - int(np.floor(.4 * len(g)))
                permutations.append(np.array([np.random.default_rng(np.random.SeedSequence([cfg.seed, 5002, d['target_index'], r, i])).permutation(size)[:120]
                                               for r in range(100)]))
            real = pd.read_csv(run / target / 'partitions.csv.gz')
            combo = pd.read_csv(run / target / 'combination_summary.csv').set_index(['split', 'heldout', 'k', 'sources'])
            diagnostic = pd.read_csv(run / target / 'decomposition.csv').set_index(['split', 'heldout', 'k', 'sources'])
            with np.load(previous / target / 'split_orders.npz', allow_pickle=False) as orders:
                for split in range(20):
                    groups = [g[orders[f'split{split:02d}_{labels[i]}'][int(np.floor(.4 * len(g))):]] for i, g in enumerate(ordered)]
                    means = [g.sum(axis=0) / len(g) for g in groups]
                    variances = [np.sum((g - mu)**2) / ((len(g) - 1) * g.shape[1]) for g, mu in zip(groups, means)]
                    for h in range(4):
                        ref = groups[h][permutations[h][:, :60]].mean(axis=1) - d['eval']
                        same = groups[h][permutations[h][:, 60:120]].mean(axis=1) - d['build']
                        baseline = None
                        for k in [1, 2, 3]:
                            members, max_combo_error, max_decomp_error = [], 0., 0.
                            for sources in combinations([g for g in range(4) if g != h], k):
                                n = 60 // k
                                # Pool actual cell rows first, in contrast to the analysis' source means.
                                cells = np.concatenate([groups[g][permutations[g][:, 60:60+n]] for g in sources], axis=1)
                                assert cells.shape[1] == 60 and h not in sources
                                q = cells.mean(axis=1) - d['build']
                                got = metrics(q, ref, same)
                                members.append(got)
                                key = (split, labels[h], k, '+'.join(labels[g] for g in sources))
                                error = np.max(np.abs(got.mean(axis=0) - combo.loc[key, columns].to_numpy(dtype=float)))
                                max_combo_error = max(max_combo_error, error)
                                mismatch = np.sum((sum(means[g] for g in sources)/k - means[h] - d['build'] + d['eval'])**2) / len(d['names'])
                                source_noise = sum(variances[g] * (1/n - 1/len(groups[g])) / k**2 for g in sources)
                                ref_noise = variances[h] * (1/60 - 1/len(groups[h]))
                                expected = np.array([mismatch, source_noise, ref_noise, mismatch + source_noise + ref_noise])
                                de = diagnostic.loc[key, ['mean_mismatch', 'source_sampling', 'reference_sampling', 'expected_mse']].to_numpy(dtype=float)
                                max_decomp_error = max(max_decomp_error, np.max(np.abs(expected - de)))
                            values = np.mean(members, axis=0)
                            if k == 1:
                                baseline = values.copy()
                            full = np.column_stack([values, values[:, :3] - baseline[:, :3]])
                            saved = real.loc[(real.split == split) & (real.heldout == labels[h]) & (real.k == k)].sort_values('repeat')
                            assert np.array_equal(saved['repeat'], np.arange(100))
                            err = np.max(np.abs(full - saved[columns + ['delta_cosine', 'delta_mse', 'delta_rmse']].to_numpy()))
                            assert max(err, max_combo_error, max_decomp_error) < 1e-10, (target, split, h, k, err)
                            rows.append(dict(target=target, split=split, heldout=labels[h], k=k,
                                comparisons=100 * len(members), maximum_arm_error=err,
                                maximum_combination_error=max_combo_error, maximum_decomposition_error=max_decomp_error))
            print(f'Verified {target}: all 56,000 comparisons and conditional decomposition', flush=True)
        table = pd.DataFrame(rows)
        assert table.comparisons.sum() == 896000
        path = out / 'numerical_checks.csv'
        table.to_csv(path, index=False)
        for relative, digest in inputs.items():
            assert sha256_file(ROOT / relative) == digest
        record.update(status='completed', finished_utc=datetime.now(timezone.utc).isoformat(),
            elapsed_seconds=time.monotonic() - t0, comparisons=int(table.comparisons.sum()),
            maximum_arm_error=float(table.maximum_arm_error.max()),
            maximum_combination_error=float(table.maximum_combination_error.max()),
            maximum_decomposition_error=float(table.maximum_decomposition_error.max()),
            inputs_verified_after=True, outputs={str(path.relative_to(ROOT)): sha256_file(path)})
        path.with_name(path.name + '.sha256').write_text(sha256_file(path) + '  ' + path.name + '\n')
        write_record()
        (out / 'manifest.json.sha256').write_text(sha256_file(out / 'manifest.json') + '  manifest.json\n')
        with (ROOT / 'results/RUNS.md').open('a') as handle:
            handle.write(f'- [{run_id}](runs/{run_id}/manifest.json): independent direct-cell/SciPy verification of all 896,000 comparisons in `{run.name}`.\n')
        print(f'COMPLETED {out}; {record["elapsed_seconds"]:.1f} seconds', flush=True)
    except BaseException as error:
        record.update(status='failed', finished_utc=datetime.now(timezone.utc).isoformat(),
            failure=dict(type=type(error).__name__, message=str(error), traceback=traceback.format_exc()))
        write_record()
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    main()
