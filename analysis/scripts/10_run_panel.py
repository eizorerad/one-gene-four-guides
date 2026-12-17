"""Run the fixed full-panel experiment; save immutable results and provenance.

Use inside a valid Slurm allocation, with the command in docs/research_workflow.md.
Successful run directories are never reused or selected implicitly by the notebook.
"""
import argparse
from dataclasses import asdict, replace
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

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ogfg.common_direction import (METRICS, LABELS, Settings, prepare_data, run_target, compare_models)
from ogfg.io import load_yaml
from ogfg.manifest import git_info, sha256_file


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def write_table(path, frame):
    compression = {"method": "gzip", "mtime": 0} if path.suffix == ".gz" else None
    frame.to_csv(path, index=False, compression=compression)


def bridge_to_notebook06(data, cfg, previous):
    old_observed = pd.read_csv(previous / "observed_summary.csv").query("split == 0")
    old_simulated = pd.read_csv(previous / "simulations.csv").query("split == 0")
    old_roles = pd.read_csv(previous / "cell_roles.csv.gz").query("split == 0")
    rows = []
    bridge_cfg = replace(cfg, construction=120, splits=1, scenarios=("fitted", "original_norms"))
    for target in ["PDHA1", "RPL29"]:
        tables, orders = run_target(data[target], bridge_cfg)
        for name, current, old, keys in [
            ("observed", tables["observed_summary"], old_observed, ["target"]),
            ("simulations", tables["simulations"], old_simulated, ["target", "scenario", "simulation"])]:
            prior = old.loc[old.target == target].sort_values(keys)
            current = current.sort_values(keys)
            assert len(prior) == len(current)
            error = np.max(np.abs(current[list(METRICS)].to_numpy() - prior[list(METRICS)].to_numpy()))
            assert error < 1e-10, f"Notebook 06 bridge failed: {target}/{name}: {error}"
            rows.append(dict(target=target, calculation=name, records=len(current), maximum_absolute_error=error))
        for i, cells in enumerate(data[target]["cells"]):
            label = LABELS[i]
            order = orders[f"split00_{label}"]
            cut = int(np.floor(cfg.fit_fraction * len(order)))
            for role, indices in [("fit", order[:cut]), ("assessment", order[cut:])]:
                prior = old_roles.query("target == @target and guide == @label and role == @role").sort_values("position")
                assert np.array_equal(cells[indices], prior.cell.to_numpy())
        print(f"Bridge {target}: all notebook-06 split-0 values and cell identities reproduced", flush=True)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/panel_common_direction_v1.yml"))
    args = parser.parse_args()
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        raise RuntimeError("Run inside an active Slurm allocation.")
    job_text = subprocess.check_output(["scontrol", "show", "job", "-o", job_id], text=True)
    job = dict(p.split("=", 1) for p in job_text.split() if "=" in p)
    if job.get("JobState") != "RUNNING":
        raise RuntimeError("The allocation is not running.")
    config_path = (ROOT / args.config).resolve()
    spec = load_yaml(config_path)
    cfg = Settings(**spec["settings"])
    if spec["targets"] != sorted(load_yaml(ROOT / "config/cohort.yml")["genes"]):
        raise ValueError("This panel protocol requires all 16 targets in fixed order.")
    started = datetime.now(timezone.utc)
    t0 = time.monotonic()
    run_id = started.strftime("%Y%m%dT%H%M%SZ") + "_panel_v1"
    out = ROOT / "results/runs" / run_id
    previous = ROOT / spec["previous_run"]
    inputs = [ROOT / "data/interim/K562_Day14_CRISPRi" / name for name in
              ["cells.csv", "genes_all.csv", "counts_csc_i.int32.bin", "counts_csc_p.float64.bin", "counts_csc_x.int32.bin", "object_summary.txt"]]
    inputs += [ROOT / name for name in ["data/raw/msigdb/h.all.v2025.1.Hs.symbols.gmt", "data/raw/coverage/K562_Day14_CRISPRi.csv",
        "config/cohort.yml", "config/protocol_v2.yml", "src/ogfg/io.py", "src/ogfg/common_direction.py", "src/ogfg/manifest.py",
        "scripts/10_run_panel.py", "tests/test_common_direction.py", "envs/lock-2026-09-08.txt", spec["protocol"], spec["decision"]]]
    inputs += [config_path] + [previous / name for name in ["manifest.json", "observed_summary.csv", "simulations.csv", "cell_roles.csv.gz"]]
    hashes = {str(p.relative_to(ROOT)): sha256_file(p) for p in inputs}
    for path in inputs:
        sibling = path.with_name(path.name + ".sha256")
        if sibling.exists() and sibling.read_text().split()[0] != hashes[str(path.relative_to(ROOT))]:
            raise ValueError(f"Input checksum mismatch: {path}")
    git = git_info()
    # Allow unrelated work in the repository, while requiring committed analysis sources.
    for path in [config_path, ROOT / spec["protocol"], ROOT / spec["decision"],
                 ROOT / "src/ogfg/common_direction.py", ROOT / "scripts/10_run_panel.py"]:
        committed = subprocess.check_output(["git", "show", git["commit"] + ":./" + str(path.relative_to(ROOT))], cwd=ROOT)
        if committed != path.read_bytes():
            raise ValueError(f"Commit analysis source before execution: {path}")
    versions = {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scipy", "pyyaml"]}
    manifest = dict(run_id=run_id, analysis=spec["analysis_id"], status="running", git=git,
        command=[sys.executable, *sys.argv], config=str(config_path.relative_to(ROOT)), parameters=asdict(cfg),
        targets=spec["targets"], protocol=spec["protocol"], decision=spec["decision"], inputs_before=hashes,
        inputs_after=None, outputs={}, started_utc=started.isoformat(), finished_utc=None,
        environment=dict(python=sys.version, packages=versions, lock_sha256=sha256_file(ROOT / "envs/lock-2026-09-08.txt")),
        resources=dict(cluster="MBZUAI", slurm_job_id=job_id, node=socket.gethostname(), cpus=int(job["NumCPUs"]),
            memory_mb=os.environ.get("SLURM_MEM_PER_NODE"), wall_seconds=spec["limits"]["wall_seconds"],
            numerical_thread_environment={k: os.environ.get(k) for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]}),
        completed_targets=[], interpretation="Conditional exploratory model checks; no calibrated test or independent biological replication")
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "manifest.json", manifest)
    def timeout_handler(signum, frame):
        raise TimeoutError(f"Panel execution interrupted by signal {signum}; resource cap {spec['limits']['wall_seconds']} seconds.")
    signal.signal(signal.SIGTERM, timeout_handler)
    signal.signal(signal.SIGALRM, timeout_handler)
    # Leave time for recording a failure before the external timeout kills the process.
    signal.setitimer(signal.ITIMER_REAL, max(1, spec["limits"]["wall_seconds"] - 15 - (time.monotonic() - t0)))
    print(f"Run {run_id}; inputs verified; commit {git['commit']}; Slurm {job_id}", flush=True)
    try:
        data, tables, audit = prepare_data(ROOT, spec["targets"], cfg)
        write_json(out / "data_audit.json", audit)
        for name, table in tables.items():
            write_table(out / (name + (".csv.gz" if name == "control_pools" else ".csv")), table)
        bridge = bridge_to_notebook06(data, cfg, previous)
        write_table(out / "notebook06_bridge.csv", bridge)
        comparisons, summaries, observations, axes_all = [], [], [], []
        for target in spec["targets"]:
            target_start = time.monotonic()
            folder = out / target
            folder.mkdir()
            result, orders = run_target(data[target], cfg, progress=lambda msg: print(msg, flush=True))
            comparison, summary = compare_models(result["observed_summary"], result["simulations"], result["model_status"])
            comparisons.append(comparison)
            summaries.append(summary)
            observations.append(result["observed_summary"])
            axes_all.append(result["axes"])
            for name, table in result.items():
                write_table(folder / (name + (".csv.gz" if name == "simulations" else ".csv")), table)
            np.savez_compressed(folder / "split_orders.npz", **orders)
            local_outputs = {p.name: sha256_file(p) for p in folder.iterdir() if p.is_file()}
            write_json(folder / "completion.json", dict(target=target, run_id=run_id, source_commit=git["commit"],
                status="completed", elapsed_seconds=time.monotonic() - target_start, outputs=local_outputs,
                model_cases=len(result["model_status"]), available_models=int(result["model_status"].status.eq("available").sum()),
                simulated_rows=len(result["simulations"])))
            manifest["completed_targets"].append(target)
            write_json(out / "manifest.json", manifest)
            print(f"Completed {target}: {len(result['simulations'])} dataset/scenario rows, {time.monotonic() - target_start:.1f} s", flush=True)
        comparison = pd.concat(comparisons, ignore_index=True)
        summary = pd.concat(summaries, ignore_index=True)
        observed = pd.concat(observations, ignore_index=True)
        axes = pd.concat(axes_all, ignore_index=True)
        for name, frame in [("comparison", comparison), ("panel_summary", summary), ("observed_summary", observed), ("axes", axes)]:
            write_table(out / (name + ".csv"), frame)
        older = pd.read_csv(previous / "observed_summary.csv")
        budget = observed.loc[observed.target.isin(["PDHA1", "RPL29"])].merge(older, on=["target", "split"],
            suffixes=("_N60", "_N120"), validate="one_to_one")
        for metric in METRICS:
            budget[metric + "_change"] = budget[metric + "_N60"] - budget[metric + "_N120"]
        write_table(out / "budget_comparison.csv", budget)
        after = {str(p.relative_to(ROOT)): sha256_file(p) for p in inputs}
        manifest["inputs_after"] = after
        if after != hashes:
            raise RuntimeError("Inputs changed during execution; this run is not valid evidence.")
        output_hashes = {}
        for p in sorted(out.rglob("*")):
            if not p.is_file() or p.name == "manifest.json" or p.name.endswith(".sha256"):
                continue
            if p.stat().st_size > spec["limits"]["max_tracked_file_bytes"]:
                raise RuntimeError(f"Result exceeds tracked-file bound: {p}")
            output_hashes[str(p.relative_to(ROOT))] = sha256_file(p)
            p.with_name(p.name + ".sha256").write_text(sha256_file(p) + "  " + p.name + "\n")
        manifest.update(status="completed", outputs=output_hashes, finished_utc=datetime.now(timezone.utc).isoformat(),
            elapsed_seconds=time.monotonic() - t0, model_cases=len(comparison), available_models=int(comparison.status.eq("available").sum()))
        write_json(out / "manifest.json", manifest)
        (out / "manifest.json.sha256").write_text(sha256_file(out / "manifest.json") + "  manifest.json\n")
        audit_record = dict(schema_version=1, claim_id="PANEL_COMMON_DIRECTION_V1",
            repository=dict(commit=git["commit"], dirty=git["dirty"]),
            command="env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 timeout --signal=TERM --kill-after=10s 1200s " + sys.executable + " scripts/10_run_panel.py",
            environment=dict(software=[dict(name=p, version=v) for p, v in versions.items()],
                hardware=f"MBZUAI {job_id}, {socket.gethostname()}, {job['NumCPUs']} CPUs, 32 GiB; one numerical thread, no GPU"),
            mathematics=dict(assertion_tested="Conditional model checks across all 16 four-guide targets at shared 60+60 budget",
                coefficient_domain="float64 means, SVD and distances; original float32 programme scoring",
                conventions="E = mean off-diagonal minus diagonal cosine distance; average 100 partitions per full dataset; unavailable fits retained",
                inputs=list(hashes), bounds=dict(targets=16, splits=20, scenarios=3, simulations=250,
                    main_maximum_evaluations=240000, bridge_evaluations=1000, wall_seconds=1200),
                non_claims=["No calibrated test or biological confidence interval", "No equivalence or causal guide mechanism",
                    "No external replication or generalization to all genes"]),
            randomness=dict(used=True, generator="NumPy PCG64, SeedSequence branches 5001/6001/5002/5003", seed=cfg.seed),
            run=dict(started_at=started.isoformat(), runtime_seconds=manifest["elapsed_seconds"], exit_status=0),
            outputs=[dict(path=p, sha256=h) for p, h in output_hashes.items()],
            checks=["Notebook 06 N=120 split-0 bridge passes within 1e-10", "All 16 cohort guide identities/counts verified",
                "All-gene UMI denominator checked", "Sparse means match direct indexing", "SVD independently agrees with eigensystem",
                "Residual covariance matches sample covariance", "Noiseless directional scenarios have zero E",
                "Paired same-RMSE invariant", "Unavailable models remain recorded", "Input hashes identical before and after run"],
            result=f"Completed {len(comparison)} target/split/scenario cases; {int(comparison.status.eq('available').sum())} available; see panel_summary.csv",
            residual_risks=["Legacy v1 schema does not enforce caps or verify execution-input freshness; project manifest separately records before/after hashes and actual timeout",
                "Empirical model misspecification and noisy norms", "Overlapping cells within one capture",
                "Control and representation uncertainty fixed", "Targets were inspected during earlier exploration"])
        write_json(out / "computation_manifest.json", audit_record)
        (out / "computation_manifest.json.sha256").write_text(sha256_file(out / "computation_manifest.json") + "  computation_manifest.json\n")
        with (ROOT / "results/RUNS.md").open("a") as handle:
            handle.write(f"- [{run_id}](runs/{run_id}/manifest.json): full 16-target panel, N=60/reference=60, 20 splits; source `{git['commit'][:7]}`.\n")
        print(f"COMPLETED {out}; {time.monotonic() - t0:.1f} seconds", flush=True)
    except BaseException as error:
        manifest.update(status="failed", finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - t0,
            failure=dict(type=type(error).__name__, message=str(error), traceback=traceback.format_exc()))
        write_json(out / "manifest.json", manifest)
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == "__main__":
    main()
