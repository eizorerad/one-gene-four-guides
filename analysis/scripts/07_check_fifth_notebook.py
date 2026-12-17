"""Check notebook 05's statistics by direct indexing and scipy.spatial distances.

Run in the project environment inside an active Slurm allocation, after notebook 05.
Only loads/prepares data; does not repeat the full simulation or write result tables.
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
        raise RuntimeError("Run inside the active Slurm allocation.")
    job = subprocess.check_output(["scontrol", "show", "job", "-o", job_id], text=True)
    if "JobState=RUNNING" not in job:
        raise RuntimeError("Allocation is not running.")
    os.chdir(ROOT)
    notebook = nbformat.read(ROOT / "notebooks/05_common_direction.ipynb", as_version=4)
    namespace = {}
    with redirect_stdout(StringIO()):
        for cell in notebook.cells:
            if cell.cell_type != "code":
                continue
            if cell.source.startswith("def simulate_target"):
                break
            exec(compile(cell.source, "notebook05_preparation", "exec"), namespace)
            namespace["display"] = lambda *args, **kwargs: None

    def direct_statistics(target, groups):
        d = namespace["data"][target]
        values = []
        for repeat in range(namespace["REPEATS"]):
            a, b = [], []
            for g, (wa, wb) in zip(groups, namespace["weights"][target]):
                a.append(g[wa.getrow(repeat).indices].mean(axis=0) - d["build"])
                b.append(g[wb.getrow(repeat).indices].mean(axis=0) - d["eval"])
            a, b = np.array(a), np.array(b)
            cosine = cdist(a, b, metric="cosine")
            rmse = cdist(a, b, metric="euclidean") / np.sqrt(a.shape[1])
            diagonal, others = np.eye(4, dtype=bool), ~np.eye(4, dtype=bool)
            same, other = cosine[diagonal].mean(), cosine[others].mean()
            values.append((same, other, other - same, rmse[diagonal].mean(), rmse[others].mean()))
        return pd.DataFrame(values, columns=["same", "other", "E", "same_RMSE", "other_RMSE"])

    for target in namespace["TARGETS"]:
        direct = direct_statistics(target, namespace["assessment"][target])
        expected = namespace["observed_parts"][target][direct.columns]
        error = np.abs(direct.to_numpy() - expected.to_numpy()).max()
        assert error < 1e-10
        print(f"{target}: direct observed statistics max error {error:.3g}")

        # Independently form a complete synthetic dataset for simulation 0.
        model, d = namespace["models"][target], namespace["data"][target]
        artificial = []
        for i, residual in enumerate(model["residuals"]):
            rng = np.random.default_rng(np.random.SeedSequence(
                [namespace["SEED"], 5003, namespace["panel_genes"].index(target), 0, i]))
            sampled = residual[rng.integers(len(residual), size=len(namespace["assessment"][target][i]))]
            artificial.append(sampled + model["means"][i] + d["cal"])
        direct_model = direct_statistics(target, artificial).mean()
        # The saved run is explicitly named in the executed notebook's final output.
        save = next(c for c in notebook.cells if c.cell_type == "code" and c.source.startswith("run_id ="))
        output = "".join(o.get("text", "") for o in save.outputs)
        run_name = output.strip().split("results/runs/")[-1]
        saved = pd.read_csv(ROOT / "results/runs" / run_name / "simulations.csv")
        record = saved.loc[(saved.target == target) & (saved.scenario == "fitted") & (saved.simulation == 0)].iloc[0]
        error = np.abs(direct_model - record[direct_model.index].astype(float)).max()
        assert error < 1e-10
        print(f"{target}: direct full synthetic dataset max error {error:.3g}")


if __name__ == "__main__":
    main()
