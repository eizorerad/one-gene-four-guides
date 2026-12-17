"""Recreate the equal-size control draws and programme maps."""

from study import DATA, RAW, TABLE
import json
import gc

import numpy as np
import pandas as pd
from scipy import sparse

SEED, N_REF = 20260908, 60
MAIN_GENE = "COTL1"
LABELS = ["g1", "g2", "g3", "g4"]
# %% [load]
meta = pd.read_csv(DATA / "cells.csv")
genes = pd.read_csv(DATA / "genes_all.csv")["gene"]
coverage = (
    meta.loc[~meta.is_control]
    .groupby(["target", "Guide"])
    .size()
    .rename("cells")
    .reset_index()
)
panel = coverage.groupby("target").agg(
    guides=("Guide", "size"), min_cells=("cells", "min")
)
PANEL_GENES = panel.index[panel.guides == 4].tolist()
assert len(PANEL_GENES) == 16

# Match the original three control pools.
pool = pd.Series("perturbation", index=meta.index)
for k, (_, group) in enumerate(meta.loc[meta.is_control].groupby("Guide", sort=True)):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, k]))
    parts = np.array_split(rng.permutation(group.index), 3)
    for name, indices in zip(["calibration", "construction", "evaluation"], parts):
        pool.loc[indices] = name
cal = np.flatnonzero(pool == "calibration")
con = np.flatnonzero(pool == "construction")
eva = np.flatnonzero(pool == "evaluation")
guide_arr = meta.Guide.to_numpy()

indices = np.memmap(DATA / "counts_csc_i.int32.bin", dtype="<i4", mode="r")
values = np.memmap(DATA / "counts_csc_x.int32.bin", dtype="<i4", mode="r")
indptr = np.fromfile(DATA / "counts_csc_p.float64.bin", dtype="<f8").astype(np.int32)
X = sparse.csr_matrix((values, indices, indptr), shape=(len(meta), len(genes)))
assert np.allclose(np.asarray(X.sum(axis=1)).ravel(), meta.total_counts)
print(
    f"{X.shape[0]:,} cells × {X.shape[1]:,} genes, control pools "
    f"calibration / construction / evaluation: {len(cal):,} / {len(con):,} / {len(eva):,}"
)

# %% [programmes]
hallmark = {}
for line in (RAW / "msigdb/h.all.v2025.1.Hs.symbols.gmt").read_text().splitlines():
    name, url, *members = line.split("\t")
    hallmark[name] = set(members)
assert len(hallmark) == 50

targets = sorted(coverage.target.unique())
wanted = set.union(*hallmark.values()) | set(targets)
selected = np.flatnonzero(genes.isin(wanted))
symbols = pd.Index(genes.iloc[selected])
counts = X[:, selected].copy()  # Raw UMIs for the same genes
detection = np.asarray(counts[cal].getnnz(axis=0)).ravel() / len(cal)
measurable = detection >= 0.01

Y = counts.astype(np.float32)
Y = sparse.diags(10_000 / meta.total_counts.to_numpy()) @ Y
Y.data = np.log1p(Y.data)
Y = Y.astype(np.float32).tocsr()
del X, values, indices
gc.collect()

programmes = sorted(hallmark)
membership = np.array(
    [
        [g in hallmark[p] and measurable[i] for p in programmes]
        for i, g in enumerate(symbols)
    ],
    dtype=np.float32,
)
member_counts = membership.sum(axis=0)
sums = (Y @ sparse.csr_matrix(membership)).toarray()
target_y = pd.DataFrame(Y[:, symbols.get_indexer(targets)].toarray(), columns=targets)
print(f"{len(symbols):,} Hallmark and target genes, {measurable.sum():,} measurable.")


# %% [map_functions]
def response_data(target):
    """Exclude the target and scale scores by the calibration standard deviation."""
    t = symbols.get_loc(target)
    n_members = member_counts - membership[t]
    keep = n_members >= 10
    corrected = (
        sums[:, keep] - target_y[target].to_numpy()[:, None] * membership[t, keep]
    )
    scores = corrected / n_members[keep]
    scale = scores[cal].std(axis=0, ddof=1)
    valid = np.isfinite(scale) & (scale > 0)
    return {
        "scores": scores[:, valid],
        "scale": scale[valid],
        "Z": scores[:, valid] / scale[valid],
        "names": np.array(programmes)[keep][valid],
        "n_members": n_members[keep][valid],
        "ids": sorted(meta.loc[meta.target == target, "Guide"].unique()),
    }


def split_guides(groups, gene_number, repeat, n_ref=N_REF):
    """Reserve n_ref randomly selected cells per guide."""
    available, reserved = [], []
    for i, group in enumerate(groups):
        rng = np.random.default_rng(
            np.random.SeedSequence([SEED, gene_number, repeat, i])
        )
        order = rng.permutation(len(group))
        reserved.append(order[:n_ref])
        available.append(order[n_ref:])
    return available, reserved


def build_map(target):
    """Return a programme map and the cell indices used for each column."""
    result = response_data(target)
    guide_cells = [np.flatnonzero(guide_arr == guide) for guide in result["ids"]]
    groups = [result["Z"][cells] for cells in guide_cells]
    available, reserved = split_guides(groups, PANEL_GENES.index(target), 0)
    control_build = result["Z"][con].mean(axis=0)
    response = np.vstack(
        [
            group[idx].mean(axis=0) - control_build
            for group, idx in zip(groups, available)
        ]
    )
    result["map"] = pd.DataFrame(response.T, index=result["names"], columns=LABELS)
    result["map_cells"] = [cells[idx] for cells, idx in zip(guide_cells, available)]
    result["held_out"] = [cells[idx] for cells, idx in zip(guide_cells, reserved)]
    result["control_build"] = control_build
    return result


cotl1 = build_map("COTL1")
# %% [null_maps]
sizes_in_map = [len(cells) for cells in cotl1["map_cells"]]
assert sum(sizes_in_map) <= len(eva)
draws = []
for r in range(200):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 808, r]))
    fake = np.split(
        rng.permutation(eva)[: sum(sizes_in_map)], np.cumsum(sizes_in_map)[:-1]
    )
    draws.append(
        np.vstack([cotl1["Z"][cells].mean(axis=0) for cells in fake])
        - cotl1["control_build"]
    )
draws = np.array(draws)  # 200 splits × 4 mock guides × programmes
null_level = np.quantile(np.abs(draws), 0.95, axis=(0, 2))
beyond = (cotl1["map"].abs() > null_level).sum()

cotl1["map"].rename_axis("programme").to_csv(TABLE / "cotl1_map.csv")
tables = []
for target in ("PDHA1", "RPL29"):
    ts = build_map(target)
    table = ts["map"].rename_axis("programme").reset_index()
    table.insert(0, "target", target)
    tables.append(table)
pd.concat(tables).to_csv(TABLE / "pdha1_rpl29_maps.csv", index=False)
info = dict(
    colour_limit=float(cotl1["map"].abs().max().max()),
    followed="HALLMARK_INTERFERON_GAMMA_RESPONSE",
    rows=len(cotl1["names"]),
    fake_splits=len(draws),
    cells_in_map=dict(zip(LABELS, sizes_in_map)),
    null_95_level=dict(zip(LABELS, map(float, null_level))),
    programmes_beyond_null=beyond.to_dict(),
    expected_if_noise=0.05 * len(cotl1["names"]),
    followed_row=cotl1["map"].loc["HALLMARK_INTERFERON_GAMMA_RESPONSE"].to_dict(),
)
(TABLE / "cotl1_fake_guides.json").write_text(json.dumps({"info": info}, indent=2))
print(info)
