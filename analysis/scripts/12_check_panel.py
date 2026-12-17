"""Independently reconstruct panel statistics from recorded cell identities.

Checks every observed target/split and artificial dataset 0 of every available
scenario. Uses direct row means and SciPy distances, not the analysis weights or
metric function. Writes a separate evidence run; the panel run remains immutable.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import traceback

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ogfg.common_direction import Settings, prepare_data, METRICS, LABELS
from ogfg.manifest import sha256_file, git_info
from ogfg.layout import verify_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id or "JobState=RUNNING" not in subprocess.check_output(["scontrol", "show", "job", "-o", job_id], text=True):
        raise RuntimeError("Run inside a valid Slurm allocation.")
    run = (ROOT / args.run).resolve()
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest["status"] != "completed":
        raise ValueError("Only verify a completed analysis run.")
    inputs, historical_runner_transitions = verify_inputs(ROOT, {**manifest["inputs_after"], **manifest["outputs"]})
    started = datetime.now(timezone.utc)
    out = ROOT / "results/runs" / (started.strftime("%Y%m%dT%H%M%SZ") + "_panel_check")
    out.mkdir(parents=True, exist_ok=False)
    record = dict(status="running", git=git_info(), command=[sys.executable, *sys.argv],
        analysis_run=manifest["run_id"], analysis_manifest_sha256=sha256_file(run / "manifest.json"),
        checker_sha256=sha256_file(Path(__file__)), slurm_job_id=job_id, node=socket.gethostname(),
        started_utc=started.isoformat(), inputs=inputs, historical_runner_transitions=historical_runner_transitions, outputs={})
    (out / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")
    try:
        cfg = Settings(**manifest["parameters"])
        data, _, _ = prepare_data(ROOT, manifest["targets"], cfg)
        rows = []
        for target, d in data.items():
            folder = run / target
            identities = pd.read_csv(folder / "cell_index.csv")
            orders = np.load(folder / "split_orders.npz", allow_pickle=False)
            real_records = pd.read_csv(folder / "observed_partitions.csv")
            sim_records = pd.read_csv(folder / "simulations.csv.gz").query("simulation == 0")
            fits = pd.read_csv(folder / "fit_summary.csv")
            axes = pd.read_csv(folder / "axes.csv")
            statuses = pd.read_csv(folder / "model_status.csv")
            by_id = []
            for i, label in enumerate(LABELS):
                saved = identities.loc[identities.guide == label].sort_values("position_in_source")
                positions = pd.Index(d["cells"][i]).get_indexer(saved.cell)
                assert (positions >= 0).all() and len(np.unique(positions)) == len(d["cells"][i])
                by_id.append(d["groups"][i][positions])
            # Rebuild the prescribed index permutations directly, without sparse weights.
            indices = []
            for i, g in enumerate(by_id):
                size = len(g) - int(np.floor(cfg.fit_fraction * len(g)))
                permutations = np.array([np.random.default_rng(np.random.SeedSequence(
                    [cfg.seed, 5002, d["target_index"], repeat, i])).permutation(size) for repeat in range(cfg.repeats)])
                reference = permutations[:, :cfg.reference]
                construction = permutations[:, cfg.reference:cfg.reference + cfg.construction]
                assert all(set(a).isdisjoint(b) for a, b in zip(construction, reference))
                indices.append((construction, reference))

            def direct(groups):
                values = []
                for repeat in range(cfg.repeats):
                    a = np.array([g[ix[0][repeat]].mean(axis=0) - d["build"] for g, ix in zip(groups, indices)])
                    b = np.array([g[ix[1][repeat]].mean(axis=0) - d["eval"] for g, ix in zip(groups, indices)])
                    cosine = cdist(a, b, "cosine")
                    rmse = cdist(a, b, "euclidean") / np.sqrt(a.shape[1])
                    diag = np.eye(4, dtype=bool)
                    same, other = cosine[diag].mean(), cosine[~diag].mean()
                    values.append((same, other, other - same, rmse[diag].mean(), rmse[~diag].mean(),
                                   np.linalg.norm(a, axis=1).mean(), np.linalg.norm(b, axis=1).mean()))
                return np.array(values)

            max_real = max_sim = max_fit = 0.
            models_checked = 0
            for split in range(cfg.splits):
                fitting, assessment = [], []
                for label, g in zip(LABELS, by_id):
                    order = orders[f"split{split:02d}_{label}"]
                    assert np.array_equal(np.sort(order), np.arange(len(g)))
                    cut = int(np.floor(cfg.fit_fraction * len(g)))
                    fitting.append(g[order[:cut]])
                    assessment.append(g[order[cut:]])
                recalculated = direct(assessment)
                saved = real_records.loc[real_records.split == split].sort_values("repeat")[list(METRICS)].to_numpy()
                error = np.max(np.abs(recalculated - saved))
                assert error < 1e-10
                max_real = max(max_real, error)
                R = np.array([g.mean(axis=0) - d["cal"] for g in fitting])
                fit = fits.loc[fits.split == split].sort_values("guide")
                error = np.max(np.abs(R - fit[d["names"]].to_numpy()))
                assert error < 1e-10
                max_fit = max(max_fit, error)
                axis_row = axes.loc[axes.split == split].iloc[0]
                axis = axis_row[d["names"]].to_numpy(float)
                values, vectors = np.linalg.eigh(R @ R.T)
                identified = values[-1] > 1e-24 and np.sqrt(max(0, values[-1])) > np.sqrt(max(0, values[-2])) * (1 + 1e-8)
                assert bool(identified) == bool(axis_row.identified)
                if identified:
                    other_axis = R.T @ vectors[:, -1]
                    other_axis /= np.linalg.norm(other_axis)
                    assert abs(abs(axis @ other_axis) - 1) < 1e-10
                assert np.allclose(R @ axis, fit.amplitude, atol=1e-10, rtol=0)
                assert np.allclose(np.linalg.norm(R, axis=1), fit.fitting_norm, atol=1e-10, rtol=0)
                cases = statuses.loc[statuses.split == split]
                for case in cases.itertuples():
                    amplitude = R @ axis if case.scenario == "fitted" else np.linalg.norm(R, axis=1)
                    expected_available = case.scenario == "zero" or (identified and (amplitude > 1e-12).all())
                    assert (case.status == "available") == expected_available
                    if not expected_available:
                        continue
                    means = np.zeros_like(R) if case.scenario == "zero" else amplitude[:, None] * axis
                    artificial = []
                    for i, g in enumerate(fitting):
                        residual = (g - g.mean(axis=0)) * np.sqrt(len(g) / (len(g) - 1))
                        rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, 5003, d["target_index"], 0, i]))
                        sampled = residual[rng.integers(0, len(g), size=len(assessment[i]))]
                        artificial.append(sampled + means[i] + d["cal"])
                    result = direct(artificial).mean(axis=0)
                    saved = sim_records.loc[(sim_records.split == split) & (sim_records.scenario == case.scenario)].iloc[0]
                    error = np.max(np.abs(result - saved[list(METRICS)].to_numpy(float)))
                    assert error < 1e-10
                    max_sim = max(max_sim, error)
                    models_checked += 1
            rows.append(dict(target=target, observed_partitions_checked=cfg.repeats * cfg.splits,
                synthetic_datasets_checked=models_checked, maximum_observed_error=max_real,
                maximum_synthetic_error=max_sim, maximum_fitting_error=max_fit))
            print(f"{target}: {cfg.splits} observed cases, {models_checked} artificial cases; max errors {max_real:.3g}/{max_sim:.3g}", flush=True)
        table = pd.DataFrame(rows)
        table.to_csv(out / "numerical_checks.csv", index=False)
        path = out / "numerical_checks.csv"
        digest = sha256_file(path)
        path.with_name(path.name + ".sha256").write_text(digest + "  " + path.name + "\n")
        for relative, digest_input in record["inputs"].items():
            assert sha256_file(ROOT / relative) == digest_input
        record.update(status="completed", finished_utc=datetime.now(timezone.utc).isoformat(),
                      outputs={str(path.relative_to(ROOT)): digest}, inputs_unchanged=True)
        (out / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")
        (out / "manifest.json.sha256").write_text(sha256_file(out / "manifest.json") + "  manifest.json\n")
        with (ROOT / "results/RUNS.md").open("a") as handle:
            handle.write(f"- [{out.name}](runs/{out.name}/manifest.json): independent verification of `{run.name}`.\n")
        print(f"COMPLETED {out}", flush=True)
    except BaseException as error:
        record.update(status="failed", finished_utc=datetime.now(timezone.utc).isoformat(), error=str(error), traceback=traceback.format_exc())
        (out / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")
        raise


if __name__ == "__main__":
    main()
