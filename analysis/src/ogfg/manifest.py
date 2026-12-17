"""Run manifests (brief §8.2): every script writing to data/processed/ or results/ records inputs, outputs,
code revision, environment lock hash, config hashes, seeds, SLURM job and host."""
from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LUSTRE = Path(os.environ.get("LUSTRE_PROJECT", REPO))


def sha256_file(p: str | Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def git_info() -> dict:
    def run(*a):
        try:
            return subprocess.check_output(["git", *a], cwd=REPO, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None
    dirty = run("status", "--porcelain")
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(dirty) if dirty is not None else None,
            "dirty_files": dirty.splitlines() if dirty else []}


def lock_hash() -> dict:
    locks = sorted((REPO / "envs").glob("lock-*.txt"))
    if not locks:
        return {"file": None, "sha256": None}
    return {"file": str(locks[-1].relative_to(REPO)), "sha256": sha256_file(locks[-1])}


def frozen_protocol_hash() -> dict:
    """sha256 of docs/protocol/frozen-<date>.md if it exists (brief §8.5)."""
    frozen = sorted((REPO / "docs" / "protocol").glob("frozen-*.md"))
    if not frozen:
        return {"file": None, "sha256": None}
    return {"file": str(frozen[-1].relative_to(REPO)), "sha256": sha256_file(frozen[-1])}


class Run:
    """Context for one manifested run.

    >>> run = Run("03_scores", purpose="programme scores per cell", configs=[...], inputs=[...])
    >>> ... write outputs ...
    >>> run.finish(outputs=[...], extra={...})
    """

    def __init__(self, step: str, purpose: str, configs: list[str | Path] = (), inputs: list[str | Path] = (),
                 seeds: dict | None = None, params: dict | None = None):
        self.t0 = time.time()
        self.step = step
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        g = git_info()
        short = (g["commit"] or "nogit")[:7]
        self.run_id = f"{stamp}_{step}_{short}"
        self.dir = REPO / "results" / "runs" / self.run_id
        self.manifest = {
            "run_id": self.run_id, "step": step, "purpose": purpose,
            "command": " ".join(sys.argv), "cwd": os.getcwd(),
            "git": g, "env_lock": lock_hash(), "frozen_protocol": frozen_protocol_hash(),
            "python": sys.version.split()[0],
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "host": socket.gethostname(),
            "start_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "configs": [self._rec(c) for c in configs],
            "inputs": [self._rec(i) for i in inputs],
            "seeds": seeds or {}, "params": params or {},
            "outputs": [], "end_utc": None, "elapsed_sec": None, "status": "running",
        }
        self.dir.mkdir(parents=True, exist_ok=False)
        self._write()

    @staticmethod
    def _rec(p: str | Path) -> dict:
        p = Path(p)
        d = {"path": str(p), "exists": p.exists()}
        if p.exists() and p.is_file():
            d["sha256"] = sha256_file(p)
            d["bytes"] = p.stat().st_size
        return d

    def _write(self):
        (self.dir / "manifest.json").write_text(json.dumps(self.manifest, indent=2, default=str) + "\n")

    def finish(self, outputs: list[str | Path] = (), extra: dict | None = None, status: str = "ok"):
        self.manifest["outputs"] = [self._rec(o) for o in outputs]
        for o in outputs:
            o = Path(o)
            if o.exists() and o.is_file():
                Path(str(o) + ".sha256").write_text(f"{sha256_file(o)}  {o.name}\n")
        if extra:
            self.manifest["extra"] = extra
        self.manifest["end_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.manifest["elapsed_sec"] = round(time.time() - self.t0, 1)
        self.manifest["status"] = status
        self._write()
        runs_md = REPO / "results" / "RUNS.md"
        if not runs_md.exists():
            runs_md.write_text("# Runs (in order)\n\n| run_id | step | purpose | commit | dirty | frozen protocol sha256 | status |\n|---|---|---|---|---|---|---|\n")
        g = self.manifest["git"]
        fp = self.manifest["frozen_protocol"]["sha256"]
        with open(runs_md, "a") as f:
            f.write(f"| {self.run_id} | {self.step} | {self.manifest['purpose']} | {(g['commit'] or '')[:7]} | {g['dirty']} | {(fp or '')[:12]} | {status} |\n")
        return self.manifest
