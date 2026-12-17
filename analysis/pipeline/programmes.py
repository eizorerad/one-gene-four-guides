"""Hallmark scores, repeated sampling, UMI sensitivity and a permutation control."""

from study import DATA, RAW, TABLE, PAPER

import numpy as np
import pandas as pd
from scipy import sparse

SEED, N_REF, REPEATS = 20260908, 60, 100
GRID = [12, 30, 60, 120, 150]
MAIN_GENE = "COTL1"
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

# The same three control pools as in notebook 01.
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
log2_umi = np.log2(meta.total_counts.to_numpy())

indices = np.memmap(DATA / "counts_csc_i.int32.bin", dtype="<i4", mode="r")
values = np.memmap(DATA / "counts_csc_x.int32.bin", dtype="<i4", mode="r")
indptr = np.fromfile(DATA / "counts_csc_p.float64.bin", dtype="<f8").astype(np.int32)
X = sparse.csr_matrix((values, indices, indptr), shape=(len(meta), len(genes)))
assert np.allclose(np.asarray(X.sum(axis=1)).ravel(), meta.total_counts)
print(f"{X.shape[0]:,} cells × {X.shape[1]:,} genes; panel: {', '.join(PANEL_GENES)}")

# %% [hallmark]
hallmark = {}
for line in (RAW / "msigdb/h.all.v2025.1.Hs.symbols.gmt").read_text().splitlines():
    name, url, *members = line.split("\t")
    hallmark[name] = set(members)
programmes = sorted(hallmark)
targets = sorted(coverage.target.unique())
selected = np.flatnonzero(genes.isin(set.union(*hallmark.values()) | set(targets)))
symbols = pd.Index(genes.iloc[selected])
detection = np.asarray(X[:, selected][cal].getnnz(axis=0)).ravel() / len(cal)
measurable = detection >= 0.01


def normalise(counts, totals):
    """Notebook-01 normalisation: log1p(10^4 * x / total over all genes)."""
    out = (
        sparse.diags(10_000 / np.asarray(totals, dtype=float))
        @ counts.astype(np.float32)
    ).tocsr()
    out.data = np.log1p(out.data)
    return out.astype(np.float32)


Y = normalise(X[:, selected], meta.total_counts.to_numpy())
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


# %% [functions]
def response_data(target, drop_genes=(), depth_adjust=False):
    """Notebook-01 programme scores with optional extra gene exclusion and depth adjustment."""
    rows = [symbols.get_loc(target)] + [
        symbols.get_loc(g) for g in drop_genes if g in symbols and g != target
    ]
    M = membership[rows]
    n_members = member_counts - M.sum(axis=0)
    keep = n_members >= 10
    corrected = sums[:, keep] - Y[:, rows].toarray() @ M[:, keep]
    scores = corrected / n_members[keep]
    scale = scores[cal].std(axis=0, ddof=1)
    valid = np.isfinite(scale) & (scale > 0)
    Z = scores[:, valid] / scale[valid]
    if depth_adjust:
        centred = log2_umi - log2_umi[cal].mean()
        slope = np.linalg.lstsq(
            np.c_[np.ones(len(cal)), centred[cal]], Z[cal], rcond=None
        )[0][1]
        Z = Z - np.outer(centred, slope)
    names = np.array(programmes)[keep][valid]
    ids = sorted(meta.loc[meta.target == target, "Guide"].unique())
    return (
        [Z[guide_arr == g] for g in ids],
        Z[con].mean(axis=0),
        Z[eva].mean(axis=0),
        names,
        ids,
        Z,
    )


def split_guides(groups, gene_number, repeat, n_ref=N_REF):
    available, reserved = [], []
    for i, group in enumerate(groups):
        rng = np.random.default_rng(
            np.random.SeedSequence([SEED, gene_number, repeat, i])
        )
        order = rng.permutation(len(group))
        reserved.append(order[:n_ref])
        available.append(order[n_ref:])
    return available, reserved


def distances(a, b):
    norm = np.linalg.norm(a, axis=1)[:, None] * np.linalg.norm(b, axis=1)[None, :]
    similarity = np.divide(
        a @ b.T, norm, out=np.full(norm.shape, np.nan), where=norm > 0
    )
    return {
        "cosine": 1 - np.clip(similarity, -1, 1),
        "rmse": np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).mean(axis=2)),
    }


def experiment_full(
    target, grid, groups=None, build_mean=None, eval_mean=None, **options
):
    """Notebook-01 experiment() without averaging: every construction -> reference pair is kept.

    build = 0..3 is a single guide, build = -1 is the pool of the three guides other than `ref`."""
    if groups is None:
        groups, build_mean, eval_mean, *_ = response_data(target, **options)
    rows = []
    for repeat in range(REPEATS):
        avail, reserve = split_guides(groups, PANEL_GENES.index(target), repeat)
        references = np.vstack(
            [g[r].mean(axis=0) - eval_mean for g, r in zip(groups, reserve)]
        )
        for n in grid:
            single = np.vstack(
                [g[a[:n]].mean(axis=0) - build_mean for g, a in zip(groups, avail)]
            )
            thirds = np.vstack(
                [g[a[: n // 3]].mean(axis=0) for g, a in zip(groups, avail)]
            )
            pooled = np.vstack(
                [
                    np.delete(thirds, j, axis=0).mean(axis=0) - build_mean
                    for j in range(4)
                ]
            )
            errors, pool_errors = (
                distances(single, references),
                distances(pooled, references),
            )
            for metric in errors:
                for i in range(4):
                    rows += [
                        (target, repeat, n, metric, i, j, errors[metric][i, j])
                        for j in range(4)
                    ]
                    rows.append(
                        (target, repeat, n, metric, -1, i, pool_errors[metric][i, i])
                    )
    return pd.DataFrame(
        rows, columns=["target", "repeat", "N", "metric", "build", "ref", "value"]
    )


def arms(full):
    """Collapse to the notebook-01 arms: same, other, pool3 (means over guides, then repeats)."""
    keys = ["target", "N", "metric"]
    same = full.loc[full.build == full.ref].groupby(keys).value.mean()
    other = (
        full.loc[(full.build >= 0) & (full.build != full.ref)]
        .groupby(keys)
        .value.mean()
    )
    pool3 = full.loc[full.build == -1].groupby(keys).value.mean()
    out = pd.concat({"same": same, "other": other, "pool3": pool3}, axis=1)
    out["E"] = out.other - out.same
    out["pool_gain"] = out.other - out.pool3
    return out.reset_index()


main_full = experiment_full(MAIN_GENE, GRID)
panel_full = pd.concat(
    [main_full.loc[main_full.N == 120]]
    + [experiment_full(t, [120]) for t in PANEL_GENES if t != MAIN_GENE],
    ignore_index=True,
)
panel_arms = arms(panel_full).query("metric == 'cosine'").set_index("target")


def target_effects(target, ids):
    """Notebook-01 target suppression plus a cell bootstrap interval (guide and calibration cells resampled)."""
    y = np.expm1(target_y[target].to_numpy())
    base = y[cal]
    rng = np.random.default_rng(
        np.random.SeedSequence([SEED, PANEL_GENES.index(target), 99])
    )
    rows = []
    for guide in ids:
        a = y[guide_arr == guide]
        boot = [
            rng.choice(a, len(a)).mean() / rng.choice(base, len(base)).mean()
            for _ in range(300)
        ]
        boot = np.log2(
            np.maximum(boot, 2.0**-8)
        )  # a resample without any detected molecule is shown as -8
        rows.append(
            {
                "Guide": guide,
                "log2_ratio": np.log2(a.mean() / base.mean()),
                "ci_low": np.nanpercentile(boot, 2.5),
                "ci_high": np.nanpercentile(boot, 97.5),
                "detected_pert": (a > 0).mean(),
                "detected_ctrl": (base > 0).mean(),
            }
        )
    return pd.DataFrame(rows)


guide_rows = []
for target in PANEL_GENES:
    G, build_mean, _, _, ids, Z = response_data(target)
    var_con = Z[con].var(axis=0, ddof=1).sum() / len(con)
    var_eva = Z[eva].var(axis=0, ddof=1).sum() / len(eva)
    knock = target_effects(target, ids).set_index("Guide")
    f = panel_full.loc[(panel_full.target == target) & (panel_full.metric == "cosine")]
    same_i = f.loc[f.build == f.ref].groupby("ref").value.mean()
    for i, (guide, cells) in enumerate(zip(ids, G)):
        observed = cells.mean(axis=0) - build_mean
        noise_all = cells.var(axis=0, ddof=1).sum() / len(cells) + var_con
        signal2 = max((observed**2).sum() - noise_all, 0.0)
        noise_build = cells.var(axis=0, ddof=1).sum() / 120 + var_con
        noise_ref = cells.var(axis=0, ddof=1).sum() / N_REF + var_eva
        guide_rows.append(
            {
                "target": target,
                "guide": f"g{i + 1}",
                "Guide": guide,
                "cells": len(cells),
                "median_UMI": int(
                    np.median(meta.total_counts.to_numpy()[guide_arr == guide])
                ),
                "target_log2": knock.loc[guide, "log2_ratio"],
                "target_ci_low": knock.loc[guide, "ci_low"],
                "target_ci_high": knock.loc[guide, "ci_high"],
                "target_detected": knock.loc[guide, "detected_pert"],
                "target_detected_ctrl": knock.loc[guide, "detected_ctrl"],
                "raw_norm": np.linalg.norm(observed),
                "signal": np.sqrt(signal2),
                "noise_N120": np.sqrt(noise_build),
                "noise_ref60": np.sqrt(noise_ref),
                "same_predicted": 1
                - signal2 / np.sqrt((signal2 + noise_build) * (signal2 + noise_ref)),
                "same_observed": same_i[i],
            }
        )
guides = pd.DataFrame(guide_rows)
# %% [depth_guides]
shift_rows = []
control_log2 = np.median(log2_umi[meta.is_control.to_numpy()])
for target in PANEL_GENES:
    G_t, build_t, _, _, ids_t, _ = response_data(target)
    for i, (guide, cells) in enumerate(zip(ids_t, G_t)):
        shift_rows.append(
            {
                "target": target,
                "guide": f"g{i + 1}",
                "log2_UMI_vs_control": np.median(log2_umi[guide_arr == guide])
                - control_log2,
                "mean_programme_shift": (cells.mean(axis=0) - build_t).mean(),
            }
        )
shifts = pd.DataFrame(shift_rows)
rho = (
    shifts[["log2_UMI_vs_control", "mean_programme_shift"]]
    .corr(method="spearman")
    .iloc[0, 1]
)

adjusted_full = pd.concat(
    [experiment_full(tg, [120], depth_adjust=True) for tg in PANEL_GENES],
    ignore_index=True,
)
adjusted_arms = arms(adjusted_full).query("metric == 'cosine'").set_index("target")
# %% [null]
null_rows = []
for target in PANEL_GENES:
    G_t, build_t, eval_t, *_ = response_data(target)
    stacked = np.vstack(G_t)
    bounds = np.cumsum([0] + [len(g) for g in G_t])
    for p in range(20):
        order = np.random.default_rng(
            np.random.SeedSequence([SEED, PANEL_GENES.index(target), 500 + p])
        ).permutation(len(stacked))
        fake = [stacked[order[bounds[i] : bounds[i + 1]]] for i in range(4)]
        a = (
            arms(experiment_full(target, [120], fake, build_t, eval_t))
            .query("metric == 'cosine'")
            .iloc[0]
        )
        null_rows.append(
            {"target": target, "permutation": p, "E": a.E, "pool_gain": a.pool_gain}
        )
null = pd.DataFrame(null_rows)
null_summary = null.groupby("target").agg(
    E_null_min=("E", "min"),
    E_null_max=("E", "max"),
    gain_null_min=("pool_gain", "min"),
    gain_null_max=("pool_gain", "max"),
)
null_summary = panel_arms[["same", "E", "pool_gain"]].join(null_summary)
null_summary["E_above_null"] = null_summary.E > null_summary.E_null_max
null_summary["gain_above_null"] = null_summary.pool_gain > null_summary.gain_null_max
null_summary["guides_with_signal"] = guides.groupby("target").signal.apply(
    lambda s: int((s > 0.3).sum())
)

result = panel_arms[["same", "other", "E", "pool_gain"]].join(
    null_summary[["E_null_min", "E_null_max", "E_above_null", "guides_with_signal"]]
)
result["E_depth_adjusted"] = adjusted_arms.E
result["same_depth_adjusted"] = adjusted_arms.same
result.to_csv(TABLE / "panel_N120.csv")
result[["same", "other", "E", "E_depth_adjusted", "same_depth_adjusted"]].to_csv(
    PAPER / "direction.csv"
)
shifts.to_csv(TABLE / "depth_shift.csv", index=False)
guides.to_csv(TABLE / "guide_signal.csv", index=False)
capture = {
    "cells in the capture": len(meta),
    "genes": len(genes),
    "guides (targeting + control)": meta.Guide.nunique(),
    "control cells": meta.is_control.sum(),
    "control guides": meta[meta.is_control].Guide.nunique(),
    "cells of the 16 genes": meta.target.isin(PANEL_GENES).sum(),
    "calibration controls": len(cal),
    "construction controls": len(con),
    "evaluation controls": len(eva),
    "measurable Hallmark/target genes": measurable.sum(),
    "programmes": len(programmes),
    "smallest guide (cells)": guides.cells.min(),
}
frame = pd.Series(capture, name="value").rename_axis("item")
frame.to_csv(PAPER / "capture.csv")
frame.to_csv(TABLE / "data_overview.csv")
