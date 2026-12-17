"""Small manifested runner for the explicitly authorized modality comparison."""
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import signal
import socket
import subprocess
import sys
import time
import traceback

from .manifest import git_info, sha256_file

ROOT = Path(__file__).resolve().parents[2]
THREADS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')


def write_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def save_csv(path, table):
    path = Path(path)
    table.to_csv(path, index=False, compression={'method': 'gzip', 'mtime': 0} if path.suffix == '.gz' else None)


class RunRecord:
    def __init__(self, step, inputs, sources, parameters=None, seconds=1200):
        self.t0 = time.monotonic()
        self.started = datetime.now(timezone.utc)
        job = os.environ.get('SLURM_JOB_ID')
        if not job:
            raise RuntimeError('An active Slurm allocation is required.')
        slurm = subprocess.check_output(['scontrol', 'show', 'job', '-o', job], text=True)
        if 'JobState=RUNNING' not in slurm or f'NodeList={socket.gethostname()}' not in slurm:
            raise RuntimeError('The running Slurm job must include this node.')
        if any(os.environ.get(k) != '1' for k in THREADS):
            raise RuntimeError('Set all four numerical-library thread limits to 1.')
        git = git_info()
        for p in sources:
            if subprocess.check_output(['git', 'show', git['commit'] + ':./' + str(p)], cwd=ROOT) != (ROOT / p).read_bytes():
                raise ValueError(f'Commit execution source first: {p}')
        self.dir = ROOT / 'results/runs' / (self.started.strftime('%Y%m%dT%H%M%SZ') + '_' + step)
        self.dir.mkdir(parents=True, exist_ok=False)
        files = sorted(set(map(str, [*inputs, *sources, 'envs/lock-2026-09-08.txt'])))
        self.record = dict(run_id=self.dir.name, analysis=step, status='running', git=git,
            argv=[sys.executable, *sys.argv], cwd=str(ROOT), parameters=parameters or {},
            started_utc=self.started.isoformat(), inputs_before={p: sha256_file(ROOT / p) for p in files},
            outputs={}, environment=dict(python=sys.version, packages={p: importlib.metadata.version(p)
                for p in ['numpy', 'pandas', 'scipy', 'pyyaml', 'matplotlib', 'nbformat', 'nbclient']}),
            resources=dict(cluster='MBZUAI', slurm_job_id=job, node=socket.gethostname(),
                slurm=slurm.strip(), wall_seconds=seconds, numerical_threads={k: os.environ[k] for k in THREADS},
                affinity_cpus=sorted(os.sched_getaffinity(0)), memory_limit_source='Slurm cgroup allocation'))
        write_json(self.dir / 'manifest.json', self.record)
        def timed_out(signum, frame):
            raise TimeoutError(f'{step}: signal {signum}, wall limit {seconds}s')
        signal.signal(signal.SIGALRM, timed_out)
        signal.signal(signal.SIGTERM, timed_out)
        signal.setitimer(signal.ITIMER_REAL, max(1, seconds - (time.monotonic() - self.t0)))
        print(f'RUN {self.dir}; source {git["commit"][:7]}; Slurm {job}', flush=True)

    def __enter__(self):
        return self

    def finish(self, extra=None, external_outputs=()):
        after = {p: sha256_file(ROOT / p) for p in self.record['inputs_before']}
        self.record['inputs_after'] = after
        if after != self.record['inputs_before']:
            raise ValueError('Execution inputs changed during the run.')
        paths = sorted(p for p in self.dir.rglob('*') if p.is_file() and
                       p.name not in ('manifest.json', 'computation_manifest.json') and not p.name.endswith('.sha256'))
        for p in [*paths, *(ROOT / p for p in external_outputs)]:
            if self.dir in p.parents and p.stat().st_size >= 5_000_000:
                raise ValueError(f'Partition the oversized tracked output: {p}')
            digest = sha256_file(p)
            self.record['outputs'][str(p.relative_to(ROOT))] = digest
            side = p.with_name(p.name + '.sha256')
            expected = digest + '  ' + p.name + '\n'
            if side.exists() and side.read_text() != expected:
                raise ValueError(f'Existing output checksum differs: {p}')
            if not side.exists():
                side.write_text(expected)
        self.record.update(extra or {})
        self.record.update(status='completed', finished_utc=datetime.now(timezone.utc).isoformat(),
            elapsed_seconds=time.monotonic() - self.t0,
            peak_self_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            peak_child_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        write_json(self.dir / 'manifest.json', self.record)
        (self.dir / 'manifest.json.sha256').write_text(sha256_file(self.dir / 'manifest.json') + '  manifest.json\n')
        with (ROOT / 'results/RUNS.md').open('a') as handle:
            handle.write(f'- [{self.dir.name}](runs/{self.dir.name}/manifest.json): {self.record["analysis"]}; source `{self.record["git"]["commit"][:7]}`.\n')
        signal.setitimer(signal.ITIMER_REAL, 0)
        print(f'COMPLETED {self.dir}; {self.record["elapsed_seconds"]:.1f}s', flush=True)

    def __exit__(self, cls, error, tb):
        signal.setitimer(signal.ITIMER_REAL, 0)
        if error is not None:
            self.record.update(status='failed', elapsed_seconds=time.monotonic() - self.t0,
                finished_utc=datetime.now(timezone.utc).isoformat(),
                failure=dict(type=cls.__name__, message=str(error), traceback=''.join(traceback.format_exception(cls, error, tb))))
            write_json(self.dir / 'manifest.json', self.record)
        elif self.record['status'] != 'completed':
            raise RuntimeError('Run finished without recording completion.')
        return False


def verify_manifest(path):
    path = Path(path)
    record = json.loads(path.read_text())
    if record['status'] != 'completed':
        raise ValueError(f'Incomplete input run: {path}')
    if sha256_file(path) != path.with_name(path.name + '.sha256').read_text().split()[0]:
        raise ValueError(f'Manifest hash mismatch: {path}')
    for p, digest in record['outputs'].items():
        if sha256_file(ROOT / p) != digest:
            raise ValueError(f'Input output changed: {p}')
    return record
