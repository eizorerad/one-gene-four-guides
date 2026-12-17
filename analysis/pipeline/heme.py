"""Recalculate the PDHA1 programme and standardize to the control depth distribution."""

from study import ROOT, PAPER
import gc

import numpy as np
import pandas as pd
from scipy import sparse
from ogfg.io import load_cells, load_genes, load_counts_csc, read_gmt

DATA = ROOT / "data/interim/K562_Day14_CRISPRi"
GMT = ROOT / "data/raw/msigdb/h.all.v2025.1.Hs.symbols.gmt"
TARGET, PROGRAMME, SEED = "PDHA1", "HALLMARK_HEME_METABOLISM", 20260908
MARKERS, LABELS = ["SLC25A37", "HMBS"], ["g1", "g2", "g3", "g4"]
QUANTILES, THRESHOLD_Q = [0.10, 0.25, 0.50, 0.75, 0.90], [0.75, 0.90, 0.95]
all_meta = load_cells(DATA)
genes = load_genes(DATA)["gene"]
guide_counts = all_meta.loc[~all_meta.is_control].groupby("target").Guide.nunique()
panel_genes = guide_counts.index[guide_counts == 4].sort_values().tolist()
pool_all = pd.Series("perturbation", index=all_meta.index)
for k, (_, group) in enumerate(
    all_meta.loc[all_meta.is_control].groupby("Guide", sort=True)
):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, k]))
    for name, idx in zip(
        ["calibration", "construction", "evaluation"],
        np.array_split(rng.permutation(group.index), 3),
    ):
        pool_all.loc[idx] = name
selected = (all_meta.is_control | (all_meta.target == TARGET)).to_numpy()
meta = all_meta.loc[selected].reset_index(drop=True)
pool = pool_all.loc[selected].reset_index(drop=True)
guide_ids = sorted(meta.loc[meta.target == TARGET, "Guide"].unique())
groups = pd.Series("control", index=meta.index)
for i, guide in enumerate(guide_ids):
    rows = np.flatnonzero(meta.Guide == guide)
    rng = np.random.default_rng(
        np.random.SeedSequence([SEED, panel_genes.index(TARGET), 0, i])
    )
    order = rng.permutation(rows)
    pool.loc[order[:60]], pool.loc[order[60:]] = "reserved", "guide_map"
    groups.loc[rows] = LABELS[i]
cal, con = [np.flatnonzero(pool == name) for name in ["calibration", "construction"]]
assert len(guide_ids) == 4
hallmark_genes = set(read_gmt(GMT)[PROGRAMME])
selected_genes = np.flatnonzero(genes.isin(hallmark_genes | set(MARKERS) | {TARGET}))
symbols = pd.Index(genes.iloc[selected_genes])
X_all = load_counts_csc(DATA)
X = X_all[:, selected].T.tocsr()
del X_all
assert np.allclose(np.asarray(X.sum(axis=1)).ravel(), meta.total_counts)
X = X[:, selected_genes]
detected = np.asarray(X[cal].getnnz(axis=0)).ravel() / len(cal)
members = np.asarray(symbols.isin(hallmark_genes) & (symbols != TARGET)) & (
    detected >= 0.01
)
assert members.sum() >= 10
Y = sparse.diags(10_000 / meta.total_counts.to_numpy()) @ X.astype(np.float32)
Y.data = np.log1p(Y.data)
Y = Y.astype(np.float32).tocsr()
del X
gc.collect()
print(f"Measurable programme genes: {members.sum()}; cells: {len(meta):,}")
raw_score = np.asarray(Y[:, members].sum(axis=1)).ravel() / members.sum()
scale = raw_score[cal].std(ddof=1)
score = (raw_score - raw_score[con].mean()) / scale
cells = meta[["cell", "Guide", "total_counts", "pct_mito"]].copy()
cells["group"], cells["pool"], cells["score"] = groups, pool, score
for gene in MARKERS:
    cells[gene] = Y[:, symbols.get_loc(gene)].toarray().ravel()
analysis = cells.loc[cells.pool.isin(["construction", "guide_map"])].copy()
ORDER = ["control", *LABELS]
samples = {
    name: analysis.loc[analysis.group == name, "score"].to_numpy() for name in ORDER
}
quantiles = pd.DataFrame(
    {name: np.quantile(values, QUANTILES) for name, values in samples.items()},
    index=QUANTILES,
).T
quantiles.index.name = "group"
distribution = pd.DataFrame(
    {
        name: {"cells": len(v), "mean": v.mean(), "sd": v.std(ddof=1)}
        for name, v in samples.items()
    }
).T.join(quantiles)
distribution["cells"] = distribution.cells.astype(int)
thresholds = pd.Series(
    np.quantile(score[cal], THRESHOLD_Q), index=THRESHOLD_Q, name="threshold"
)
umi_edges = np.quantile(
    cells.loc[cells.pool == "calibration", "total_counts"], [0.25, 0.50, 0.75]
)
assert len(np.unique(umi_edges)) == 3
analysis["umi_band"] = pd.cut(
    analysis.total_counts, [-np.inf, *umi_edges, np.inf], labels=False
)
analysis["high"] = analysis.score > thresholds.loc[0.90]
analysis["both_markers"] = (analysis.SLC25A37 > 0) & (analysis.HMBS > 0)
band_index = pd.MultiIndex.from_product([ORDER, range(4)], names=["group", "umi_band"])
bands = (
    analysis.groupby(["group", "umi_band"])
    .agg(
        cells=("score", "size"),
        mean_score=("score", "mean"),
        median_score=("score", "median"),
        high_fraction=("high", "mean"),
        both_fraction=("both_markers", "mean"),
        median_UMI=("total_counts", "median"),
    )
    .reindex(band_index)
)
assert (bands.cells > 0).all() and bands.cells.sum() == len(analysis)
umi_boundaries = pd.DataFrame(
    {"lower": [-np.inf, *umi_edges], "upper": [*umi_edges, np.inf]}
)
weights = bands.loc["control", "cells"] / bands.loc["control", "cells"].sum()
assert np.isclose(weights.sum(), 1)
standardized = pd.DataFrame(index=pd.Index(ORDER, name="group"))
for metric, raw_column in [
    ("mean_score", "score"),
    ("high_fraction", "high"),
    ("both_fraction", "both_markers"),
]:
    standardized[f"raw_{metric}"] = analysis.groupby("group")[raw_column].mean()
    standardized[f"weighted_{metric}"] = (
        bands[metric].unstack("umi_band").mul(weights, axis=1).sum(axis=1)
    )
assert np.allclose(
    standardized.loc["control"].iloc[::2], standardized.loc["control"].iloc[1::2]
)

distribution["se_of_mean"] = distribution.sd / np.sqrt(distribution.cells)
distribution.to_csv(PAPER / "heme.csv", index_label="group")
standardized.to_csv(PAPER / "heme_weighted.csv")
