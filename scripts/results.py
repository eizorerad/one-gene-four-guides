"""Recompute the paper's main comparisons from the supplied study exports."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "notebooks/data"
RUNS = ROOT / "data/runs"
TRANSFER = RUNS / "20260909T151137Z_guide_transfer_v1"
SIMULATION = RUNS / "20261029T070018Z_p4_c2_real"
CONTROL = "K562_Day14_CRISPRi"
MIXED = "K562_Day14_mock_mixed"


def guide_strength():
    """Use all assigned cells to estimate knockdown and an unadjusted g4–g2 interval."""
    guides = pd.read_csv(INPUT / "guide_table.csv")
    cotl1 = guides.query("gene == 'COTL1'").set_index("guide")
    difference = cotl1.at["g4", "kd"] - cotl1.at["g2", "kd"]
    # The same calibration mean cancels out of the log ratio difference.
    se = np.hypot(cotl1.at["g4", "se_guide"], cotl1.at["g2", "se_guide"])
    ci = pd.Series(
        {
            "estimate_log2": difference,
            "se": se,
            "low95": difference - 1.96 * se,
            "high95": difference + 1.96 * se,
        }
    )
    return cotl1[["cells", "kd", "kd_low", "kd_high"]], ci


def volcano():
    """Count changes in RNA after sampling 795 cells per guide. Exclude the target."""
    profiles = pd.read_csv(INPUT / "volcano_COTL1.csv.gz")
    sample = profiles[profiles.panel.isin(["g2", "g4"]) & ~profiles.is_target].copy()
    significant = sample.log10q < np.log10(0.05)
    sample["down"] = significant & (sample.z < 0)
    sample["up"] = significant & (sample.z > 0)
    counts = sample.groupby("panel")[["down", "up"]].sum()
    count_table = pd.read_csv(INPUT / "moved_genes_panel_summary.csv")
    matched = count_table.query("gene == 'COTL1'").set_index("panel")
    counts = counts.join(matched[["N", "target log2fc (N cells)"]])
    g2 = sample[sample.panel == "g2"].copy()
    guides = pd.read_csv(INPUT / "guide_table.csv")
    label = guides.query("gene == 'COTL1' and guide == 'g2'").Guide.item()
    matches = pd.read_csv(
        RUNS / "20260927T202534Z_notebook01_5/promoter_sites_le3mm.csv"
    )
    sites = matches[(matches.Guide == label) & (matches.mismatches <= 3)]
    g2["promoter match"] = g2.gene.isin(sites.gene)
    overlap = g2.groupby("promoter match").down.agg(["sum", "size"])
    overlap.columns = ["decreased", "tested"]
    hits = sites[sites.gene.isin(g2.loc[g2.down, "gene"])]
    return (
        counts,
        overlap,
        hits[["gene", "chrom", "site_start", "strand", "mismatches"]].drop_duplicates(),
    )


def controls():
    """Compare capture-specific same-guide distances at full precision."""
    index = json.loads((ROOT / "analysis/config/timecourse_runs_v1.json").read_text())
    series = {}
    for label, run in index["runs"].items():
        if label != "audit":
            path = RUNS / Path(run).name / "part1.csv"
            series[label] = pd.read_csv(path, index_col="target")["same"]
    return pd.DataFrame(series).sort_index()


def transfer():
    """Compare k = 3 to k = 1 within the same target and split."""
    errors = pd.read_csv(TRANSFER / "combination_summary.csv")
    mean = errors.groupby(["target", "split", "k"])[["cosine", "mse"]].mean()
    delta = mean.xs(3, level="k") - mean.xs(1, level="k")
    summary = pd.DataFrame(index=delta.index.unique("target"))
    for metric in ("cosine", "mse"):
        series = delta[metric].groupby(level="target")
        summary["delta_" + metric + "_k3"] = series.median()
        summary[metric + "_better_splits_k3"] = (
            (delta[metric] < 0).groupby(level="target").sum()
        )
    summary["delta_cosine_k3_min"] = delta.cosine.groupby(level="target").min()
    summary["delta_cosine_k3_max"] = delta.cosine.groupby(level="target").max()
    return delta, summary


def external():
    """Equal-weight recurrence, add-one Monte Carlo p, influence and calibration."""
    rows = pd.read_csv(RUNS / "20261024T052432Z_ms_recurrence/genes.csv")
    recurrence = rows[rows.variant == "primary"].set_index("target").T1_obs
    decision = json.loads((SIMULATION / "result.json").read_text())["decision"]
    p = (decision["exceedances"] + 1) / (decision["B"] + 1)
    influence = pd.read_csv(SIMULATION / "leave_out.csv")
    strata = influence[influence.left_out == "stratum"].set_index("unit").p
    rows = pd.read_csv(RUNS / "20261029T062108Z_p4_c2_admission_collect/rows.csv")
    calibration = rows.query("kind == 'size' and representation == 'depth'").copy()
    flagged = (~calibration.s2_pass).groupby(calibration.tier).agg(["sum", "size"])
    return recurrence, p, strata, flagged
