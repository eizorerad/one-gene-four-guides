"""Independently check notebook 06 by saved cell identities and SciPy distances.

Reconstruct all 40 real assessment cases and simulation 0 for each available
model/split. Does not repeat the full simulation or modify result files.
"""
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import subprocess

import nbformat
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]


def main():
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        raise RuntimeError("Run inside an active Slurm allocation.")
    job = subprocess.check_output(["scontrol", "show", "job", "-o", job_id], text=True)
    if "JobState=RUNNING" not in job:
        raise RuntimeError("Allocation is not running.")
    os.chdir(ROOT)
    notebook = nbformat.read(ROOT / "notebooks/06_fitting_stability.ipynb", 4)
    ns = {}
    with redirect_stdout(StringIO()):
        for cell in notebook.cells:
            if cell.cell_type != "code":
                continue
            if cell.source.startswith("def simulate_split"):
                break
            exec(compile(cell.source, "notebook06_preparation", "exec"), ns)
            ns["display"] = lambda *args, **kwargs: None
    save = next(c for c in notebook.cells if c.cell_type == "code" and c.source.startswith("run_id ="))
    output = "".join(o.get("text", "") for o in save.outputs)
    run_name = output.strip().split("results/runs/")[-1]
    run = ROOT / "results/runs" / run_name
    roles = pd.read_csv(run / "cell_roles.csv.gz")
    real_records = pd.read_csv(run / "observed_partitions.csv")
    simulated_records = pd.read_csv(run / "simulations.csv").query("simulation == 0")
    fit_records = pd.read_csv(run / "fit_summary.csv")
    axis_records = pd.read_csv(run / "axes.csv")
    statuses = pd.read_csv(run / "model_status.csv")

    def direct_statistics(target, groups):
        d = ns["data"][target]
        values = []
        for repeat in range(ns["REPEATS"]):
            a, b = [], []
            for g, (_, (build, ref)) in zip(groups, ns["weights"][target]):
                a.append(g[build[repeat]].mean(axis=0) - d["build"])
                b.append(g[ref[repeat]].mean(axis=0) - d["eval"])
            a, b = np.array(a), np.array(b)
            cosine = cdist(a, b, metric="cosine")
            rmse = cdist(a, b, metric="euclidean") / np.sqrt(a.shape[1])
            diagonal = np.eye(4, dtype=bool)
            same, other = cosine[diagonal].mean(), cosine[~diagonal].mean()
            values.append((same, other, other - same, rmse[diagonal].mean(), rmse[~diagonal].mean(),
                           np.linalg.norm(a, axis=1).mean(), np.linalg.norm(b, axis=1).mean()))
        return pd.DataFrame(values, columns=["same", "other", "E", "same_RMSE", "other_RMSE",
                                            "construction_norm", "reference_norm"])

    for target in ns["TARGETS"]:
        maximum_real, maximum_sim, maximum_fit = 0., 0., 0.
        n_models = 0
        d = ns["data"][target]
        for split in ns["SPLITS"]:
            fitting, assessment = [], []
            for i, (g, rows) in enumerate(zip(d["groups"], d["rows"])):
                identities = pd.Index(ns["meta"].cell.iloc[rows])
                label = ns["LABELS"][i]
                assigned = roles.query("target == @target and split == @split and guide == @label")
                for role, destination in [("fit", fitting), ("assessment", assessment)]:
                    selected = assigned.query("role == @role").sort_values("position")
                    positions = identities.get_indexer(selected.cell)
                    assert (positions >= 0).all() and len(np.unique(positions)) == len(positions)
                    destination.append(g[positions])
            direct = direct_statistics(target, assessment)
            saved = real_records.query("target == @target and split == @split").sort_values("repeat")
            error = np.abs(direct.to_numpy() - saved[direct.columns].to_numpy()).max()
            assert error < 1e-10
            maximum_real = max(maximum_real, error)

            # Direct fitting means and an independent 4x4 eigensystem.
            R = np.array([g.mean(axis=0) - d["cal"] for g in fitting])
            recorded_fit = fit_records.query("target == @target and split == @split").sort_values("guide")
            fit_error = np.abs(R - recorded_fit[d["names"]].to_numpy()).max()
            assert fit_error < 1e-10
            maximum_fit = max(maximum_fit, fit_error)
            axis_record = axis_records.query("target == @target and split == @split").iloc[0]
            axis = axis_record[d["names"]].to_numpy(float)
            if axis_record.axis_identified:
                _, eigenvectors = np.linalg.eigh(R @ R.T)
                check = R.T @ eigenvectors[:, -1]
                check /= np.linalg.norm(check)
                assert abs(abs(axis @ check) - 1) < 1e-10
            assert np.allclose(R @ axis, recorded_fit.amplitude, atol=1e-10, rtol=0)
            assert np.allclose(np.linalg.norm(R, axis=1), recorded_fit.fitting_norm, atol=1e-10, rtol=0)
            cases = statuses.query("target == @target and split == @split and status == 'available'")
            for scenario in cases.scenario:
                strengths = R @ axis if scenario == "fitted" else np.linalg.norm(R, axis=1)
                artificial = []
                for i, g in enumerate(fitting):
                    residual = (g - g.mean(axis=0)) * np.sqrt(len(g) / (len(g) - 1))
                    rng = np.random.default_rng(np.random.SeedSequence(
                        [ns["SEED"], 5003, ns["panel_genes"].index(target), 0, i]))
                    sampled = residual[rng.integers(len(g), size=len(assessment[i]))]
                    artificial.append(sampled + strengths[i] * axis + d["cal"])
                direct_model = direct_statistics(target, artificial).mean()
                saved = simulated_records.query("target == @target and split == @split and scenario == @scenario").iloc[0]
                error = np.abs(direct_model - saved[direct_model.index].astype(float)).max()
                assert error < 1e-10
                maximum_sim = max(maximum_sim, error)
                n_models += 1
        print(f"{target}: {len(ns['SPLITS'])} real cases, {n_models} synthetic cases; "
              f"max errors: real {maximum_real:.3g}, synthetic {maximum_sim:.3g}, fitting {maximum_fit:.3g}")
    print(f"Checked {run_name} by saved identities and direct indexed means; all assertions passed.")


if __name__ == "__main__":
    main()
