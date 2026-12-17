# %% [setup]
from pathlib import Path
from datetime import datetime, timezone
import gc
import os

import numpy as np
import pandas as pd
from scipy import sparse
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

from ogfg.sequence_scan import read_2bit, gencode_tss, PromoterWindows, mark_mismatches

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
            if (p / "config/cohort.yml").exists())
DATA = ROOT / "data/interim/K562_Day14_CRISPRi"
RAW = ROOT / "data/raw"
NB01_RUN = ROOT / "results/runs/20260909T062126Z_notebook01"
SEED, N_REF, REPEATS = 20260908, 60, 100
GRID = [12, 30, 60, 120, 150]
MAIN_GENE = "COTL1"

plt.style.use("default")
plt.rcParams.update({"figure.dpi": 110, "font.size": 10})
pd.set_option("display.max_columns", 16)
pd.set_option("display.precision", 3)
pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 110)

# %% [load]
meta = pd.read_csv(DATA / "cells.csv")
genes = pd.read_csv(DATA / "genes_all.csv")["gene"]
coverage = (meta.loc[~meta.is_control].groupby(["target", "Guide"])
            .size().rename("cells").reset_index())
panel = coverage.groupby("target").agg(guides=("Guide", "size"), min_cells=("cells", "min"))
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
    out = (sparse.diags(10_000 / np.asarray(totals, dtype=float)) @ counts.astype(np.float32)).tocsr()
    out.data = np.log1p(out.data)
    return out.astype(np.float32)


Y = normalise(X[:, selected], meta.total_counts.to_numpy())
membership = np.array([[g in hallmark[p] and measurable[i] for p in programmes]
                       for i, g in enumerate(symbols)], dtype=np.float32)
member_counts = membership.sum(axis=0)
sums = (Y @ sparse.csr_matrix(membership)).toarray()
target_y = pd.DataFrame(Y[:, symbols.get_indexer(targets)].toarray(), columns=targets)

# Whole-transcriptome summaries per guide (all 30k genes), used for gene-level questions.
groups = pd.Series(np.where(meta.is_control, "CONTROL", meta.Guide), index=meta.index)
group_names = pd.Index(sorted(groups.unique()))
indicator = sparse.csr_matrix((np.ones(len(meta), np.float32), (group_names.get_indexer(groups), np.arange(len(meta)))),
                              shape=(len(group_names), len(meta)))
group_n = np.asarray(indicator.sum(axis=1)).ravel()
L = normalise(X, meta.total_counts.to_numpy())
gene_mean = (indicator @ L).toarray() / group_n[:, None]
L.data **= 2
gene_sq = (indicator @ L).toarray() / group_n[:, None]
L.data[:] = 1
gene_detect = (indicator @ L).toarray() / group_n[:, None]
del L
gc.collect()
control_detect = pd.Series(gene_detect[group_names.get_loc("CONTROL")], index=genes)
expressed = control_detect >= 0.05
print(f"{int(measurable.sum())} measurable Hallmark/target genes; "
      f"{int(expressed.sum()):,} genes detected in at least 5% of control cells")

# %% [functions]
def response_data(target, drop_genes=(), depth_adjust=False):
    """Notebook-01 programme scores with optional extra gene exclusion and depth adjustment."""
    rows = [symbols.get_loc(target)] + [symbols.get_loc(g) for g in drop_genes
                                         if g in symbols and g != target]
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
        slope = np.linalg.lstsq(np.c_[np.ones(len(cal)), centred[cal]], Z[cal], rcond=None)[0][1]
        Z = Z - np.outer(centred, slope)
    names = np.array(programmes)[keep][valid]
    ids = sorted(meta.loc[meta.target == target, "Guide"].unique())
    return [Z[guide_arr == g] for g in ids], Z[con].mean(axis=0), Z[eva].mean(axis=0), names, ids, Z


def split_guides(groups, gene_number, repeat, n_ref=N_REF):
    available, reserved = [], []
    for i, group in enumerate(groups):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, gene_number, repeat, i]))
        order = rng.permutation(len(group))
        reserved.append(order[:n_ref])
        available.append(order[n_ref:])
    return available, reserved


def distances(a, b):
    norm = np.linalg.norm(a, axis=1)[:, None] * np.linalg.norm(b, axis=1)[None, :]
    similarity = np.divide(a @ b.T, norm, out=np.full(norm.shape, np.nan), where=norm > 0)
    return {"cosine": 1 - np.clip(similarity, -1, 1),
            "rmse": np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).mean(axis=2))}


def experiment_full(target, grid, groups=None, build_mean=None, eval_mean=None, **options):
    """Notebook-01 experiment() without averaging: every construction -> reference pair is kept.

    build = 0..3 is a single guide, build = -1 is the pool of the three guides other than `ref`."""
    if groups is None:
        groups, build_mean, eval_mean, *_ = response_data(target, **options)
    rows = []
    for repeat in range(REPEATS):
        avail, reserve = split_guides(groups, PANEL_GENES.index(target), repeat)
        references = np.vstack([g[r].mean(axis=0) - eval_mean for g, r in zip(groups, reserve)])
        for n in grid:
            single = np.vstack([g[a[:n]].mean(axis=0) - build_mean for g, a in zip(groups, avail)])
            thirds = np.vstack([g[a[:n // 3]].mean(axis=0) for g, a in zip(groups, avail)])
            pooled = np.vstack([np.delete(thirds, j, axis=0).mean(axis=0) - build_mean for j in range(4)])
            errors, pool_errors = distances(single, references), distances(pooled, references)
            for metric in errors:
                for i in range(4):
                    rows += [(target, repeat, n, metric, i, j, errors[metric][i, j]) for j in range(4)]
                    rows.append((target, repeat, n, metric, -1, i, pool_errors[metric][i, i]))
    return pd.DataFrame(rows, columns=["target", "repeat", "N", "metric", "build", "ref", "value"])


def arms(full):
    """Collapse to the notebook-01 arms: same, other, pool3 (means over guides, then repeats)."""
    keys = ["target", "N", "metric"]
    same = full.loc[full.build == full.ref].groupby(keys).value.mean()
    other = full.loc[(full.build >= 0) & (full.build != full.ref)].groupby(keys).value.mean()
    pool3 = full.loc[full.build == -1].groupby(keys).value.mean()
    out = pd.concat({"same": same, "other": other, "pool3": pool3}, axis=1)
    out["E"] = out.other - out.same
    out["pool_gain"] = out.other - out.pool3
    return out.reset_index()


main_full = experiment_full(MAIN_GENE, GRID)
panel_full = pd.concat([main_full.loc[main_full.N == 120]] +
                       [experiment_full(t, [120]) for t in PANEL_GENES if t != MAIN_GENE], ignore_index=True)
panel_arms = arms(panel_full).query("metric == 'cosine'").set_index("target")

nb01 = pd.read_csv(NB01_RUN / "panel_overview.csv", index_col="target")
difference = (panel_arms[["same", "other", "pool3", "E", "pool_gain"]] - nb01[["same", "other", "pool3", "E", "pool_gain"]]).abs().max().max()
assert difference < 1e-6, difference
print(f"All 16 notebook-01 panel values reproduced (largest difference {difference:.1e}).")

# %% [snr]
def target_effects(target, ids):
    """Notebook-01 target suppression plus a cell bootstrap interval (guide and calibration cells resampled)."""
    y = np.expm1(target_y[target].to_numpy())
    base = y[cal]
    rng = np.random.default_rng(np.random.SeedSequence([SEED, PANEL_GENES.index(target), 99]))
    rows = []
    for guide in ids:
        a = y[guide_arr == guide]
        boot = [rng.choice(a, len(a)).mean() / rng.choice(base, len(base)).mean() for _ in range(300)]
        boot = np.log2(np.maximum(boot, 2.0 ** -8))  # a resample without any detected molecule is shown as -8
        rows.append({"Guide": guide, "log2_ratio": np.log2(a.mean() / base.mean()),
                     "ci_low": np.nanpercentile(boot, 2.5), "ci_high": np.nanpercentile(boot, 97.5),
                     "detected_pert": (a > 0).mean(), "detected_ctrl": (base > 0).mean()})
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
        signal2 = max((observed ** 2).sum() - noise_all, 0.0)
        noise_build = cells.var(axis=0, ddof=1).sum() / 120 + var_con
        noise_ref = cells.var(axis=0, ddof=1).sum() / N_REF + var_eva
        guide_rows.append({
            "target": target, "guide": f"g{i + 1}", "Guide": guide, "cells": len(cells),
            "median_UMI": int(np.median(meta.total_counts.to_numpy()[guide_arr == guide])),
            "target_log2": knock.loc[guide, "log2_ratio"],
            "target_ci_low": knock.loc[guide, "ci_low"], "target_ci_high": knock.loc[guide, "ci_high"],
            "target_detected": knock.loc[guide, "detected_pert"], "target_detected_ctrl": knock.loc[guide, "detected_ctrl"],
            "raw_norm": np.linalg.norm(observed), "signal": np.sqrt(signal2),
            "noise_N120": np.sqrt(noise_build), "noise_ref60": np.sqrt(noise_ref),
            "same_predicted": 1 - signal2 / np.sqrt((signal2 + noise_build) * (signal2 + noise_ref)),
            "same_observed": same_i[i]})
guides = pd.DataFrame(guide_rows)
r = np.corrcoef(guides.same_predicted, guides.same_observed)[0, 1]
display(guides.loc[guides.target == MAIN_GENE, ["guide", "cells", "raw_norm", "signal", "noise_N120",
                                                 "noise_ref60", "same_predicted", "same_observed"]].set_index("guide"))
print(f"All 64 guides: correlation between predicted and observed same-guide disagreement r = {r:.3f}; "
      f"guides with no detectable signal (signal = 0): {int((guides.signal == 0).sum())} of 64")

# %% [snr_figure]
fig_snr, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
ax = axes[0]
ax.scatter(guides.same_predicted, guides.same_observed, s=18, color="0.4")
for _, row in guides.loc[guides.target == MAIN_GENE].iterrows():
    ax.scatter(row.same_predicted, row.same_observed, s=40, color="tab:red")
    ax.annotate(f"COTL1 {row.guide}", (row.same_predicted, row.same_observed), fontsize=8,
                xytext=(4, -10), textcoords="offset points")
ax.plot([0, 1.05], [0, 1.05], color="black", linewidth=0.8)
ax.set(xlabel="Predicted from signal and noise only", ylabel="Observed (notebook-01 resampling)",
       title="Same-guide 1 − cosine at N = 120, 64 guides")
ax = axes[1]
order = guides.sort_values(["target", "guide"])
xpos = np.arange(len(order))
ax.bar(xpos, order.signal, color=np.where(order.target == MAIN_GENE, "tab:red", "0.55"))
ax.axhline(order.noise_N120.median(), color="tab:blue", linestyle="--", linewidth=1, label="noise length, N = 120")
ax.axhline(order.noise_ref60.median(), color="tab:blue", linestyle=":", linewidth=1, label="noise length, reference 60")
ax.set_xticks([xpos[order.target == t].mean() for t in PANEL_GENES], PANEL_GENES, rotation=90, fontsize=8)
ax.set(ylabel="Response length after noise removal (control SD)", title="Signal per guide (4 bars per target)")
ax.legend(frameon=False, fontsize=8)
plt.show()

# %% [per_guide_curves]
labels = ["g1", "g2", "g3", "g4"]
colours = dict(zip(labels, ["tab:blue", "tab:red", "tab:green", "tab:purple"]))
per_guide = []
for (n, metric), f in main_full.groupby(["N", "metric"]):
    for i, g in enumerate(labels):
        per_guide.append({"N": n, "metric": metric, "guide": g,
            "same": f.loc[(f.build == i) & (f.ref == i)].value.mean(),
            "other": f.loc[(f.build >= 0) & (f.build != i) & (f.ref == i)].value.mean(),
            "pool3": f.loc[(f.build == -1) & (f.ref == i)].value.mean()})
per_guide = pd.DataFrame(per_guide)

# The averages over the four guides are exactly the notebook-01 curves (cell 33).
nb01_curves = pd.read_csv(NB01_RUN / "COTL1_curves.csv", index_col=0)
check = per_guide.groupby(["N", "metric"])[["same", "other", "pool3"]].mean().stack().rename("value").reset_index()
check = check.rename(columns={"level_2": "arm"}).merge(nb01_curves, on=["N", "metric", "arm"], suffixes=("", "_nb01"))
assert len(check) == 30 and np.allclose(check.value, check.value_nb01, atol=1e-6)

fig_curves, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained", sharex=True)
titles = {"same": "Same guide: build on g, check on g",
          "other": "Other guide: build on another guide, check on g",
          "pool3": "Pool of three: build on the others, check on g"}
for row, (metric, ylabel) in enumerate([("cosine", "1 − cosine similarity"), ("rmse", "RMSE (control SD)")]):
    for col, arm in enumerate(["same", "other", "pool3"]):
        ax = axes[row, col]
        for g in labels:
            t = per_guide.loc[(per_guide.metric == metric) & (per_guide.guide == g)]
            ax.plot(t.N, t[arm], marker="o", markersize=3, color=colours[g], label=g)
        avg = per_guide.loc[per_guide.metric == metric].groupby("N")[arm].mean()
        ax.plot(avg.index, avg.values, color="black", linestyle="--", linewidth=1, label="notebook-01 mean")
        if metric == "cosine":
            ax.axhline(1, color="0.7", linewidth=0.8)
            ax.set_title(titles[arm], fontsize=9)
        ax.set(ylabel=ylabel if col == 0 else None, xlabel="Construction cells, N" if row == 1 else None)
axes[0, 0].legend(frameon=False, fontsize=8)
fig_curves.suptitle("COTL1: the curves of notebook-01 cell 33, split by the checked guide")
plt.show()

pairs = main_full.loc[(main_full.N == 120) & (main_full.metric == "cosine") & (main_full.build >= 0)]
pair_matrix = pairs.groupby(["build", "ref"]).value.mean().unstack()
pair_matrix.index = [f"build {g}" for g in labels]
pair_matrix.columns = [f"check {g}" for g in labels]
display(pair_matrix)

# %% [cotl1_summary]
G, build_mean, eval_mean, retained, guide_ids, Z = response_data(MAIN_GENE)
rng = np.random.default_rng(np.random.SeedSequence([SEED, 15]))
split_half = []
for cells in G:
    values_ = []
    for _ in range(50):
        order = rng.permutation(len(cells))
        half = len(cells) // 2
        a = cells[order[:half]].mean(axis=0) - build_mean
        b = cells[order[half:]].mean(axis=0) - eval_mean
        values_.append(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
    split_half.append(np.mean(values_))
cotl1 = guides.loc[guides.target == MAIN_GENE].set_index("guide")
cotl1["split_half_cosine"] = split_half
cotl1["pct_mito"] = [meta.pct_mito[guide_arr == g].median() for g in guide_ids]
display(cotl1[["cells", "target_log2", "target_detected", "raw_norm", "signal", "split_half_cosine",
               "same_observed", "median_UMI", "pct_mito"]])
print(f"Control cells: median UMI {int(meta.total_counts[meta.is_control].median())}, "
      f"median mitochondrial % {meta.pct_mito[meta.is_control].median():.2f}")

# %% [private]
def private_z(guide):
    """Per-gene z of one guide against the pooled cells of its three sibling guides (all genes)."""
    target = guide.split("_")[0]
    siblings = [g for g in coverage.Guide[coverage.target == target] if g != guide]
    k = group_names.get_loc(guide)
    s = group_names.get_indexer(siblings)
    n_s = group_n[s].sum()
    mean_s = (gene_mean[s] * group_n[s, None]).sum(axis=0) / n_s
    var_s = (gene_sq[s] * group_n[s, None]).sum(axis=0) / n_s - mean_s ** 2
    var_k = gene_sq[k] - gene_mean[k] ** 2
    se = np.sqrt(var_k / group_n[k] + var_s / n_s)
    z = pd.Series((gene_mean[k] - mean_s) / np.where(se > 0, se, np.nan), index=genes)
    return z[expressed.to_numpy()].drop(target, errors="ignore")


# GENCODE v32 still calls IFT25 by its former symbol HSPB11; the expression object uses current symbols.
tss = gencode_tss(RAW / "annotation/gencode.v32.primary_assembly.annotation.gtf.gz").replace({"gene": {"HSPB11": "IFT25"}})
gene_chrom = tss.groupby("gene").chrom.first()
private = {g: private_z(g) for g in coverage.Guide[coverage.target.isin(PANEL_GENES)]}
rows = []
for i, guide in enumerate(guide_ids):
    z = private[guide]
    top = z.sort_values().head(8)
    rows.append({"guide": labels[i], "genes_z_below_-5": int((z < -5).sum()), "genes_z_above_5": int((z > 5).sum()),
                 "strongest private decreases (z, chromosome)":
                 ", ".join(f"{gene} {v:.0f} {gene_chrom.get(gene, '?')}" for gene, v in top.items())})
display(pd.DataFrame(rows).set_index("guide"))
print(f"{MAIN_GENE} itself is on {gene_chrom[MAIN_GENE]}.")

# %% [design]
design = pd.read_csv(RAW / "authors_reference/CRISPRi_Cas9_CROPseqbenchmark-sgrna-designs.txt", sep="\t")
design["Guide"] = design["Target Gene Symbol"] + "_" + design["sgRNA Sequence"]
design = design.set_index("Guide")
design_cols = {"sgRNA 'Cut' Site TSS Offset": "TSS_offset", "On-Target Efficacy Score": "on_target_score",
               "# Off-Target Tier I Match Bin I Matches": "promoter_CFD_1",
               "# Off-Target Tier I Match Bin II Matches": "promoter_CFD_0.2-1",
               "# Off-Target Tier I Match Bin III Matches": "promoter_CFD_0.05-0.2",
               "Combined Rank": "combined_rank", "Pick Order": "pick_order"}
design_table = design.loc[guide_ids, list(design_cols)].rename(columns=design_cols)
design_table.index = labels
display(design_table)

# %% [scan]
genome = read_2bit(RAW / "genome_hg38/hg38.2bit", sorted(set(tss.chrom) & {f"chr{c}" for c in [*range(1, 23), "X", "Y"]}))
windows = PromoterWindows(tss, genome, half_width=500)
del genome
gc.collect()
site_tables = []
for guide in private:
    spacer = guide.split("_")[1]
    hits = windows.scan(spacer, max_mismatches=3)
    hits.insert(0, "Guide", guide)
    hits["alignment"] = [mark_mismatches(spacer, p) for p in hits.protospacer]
    site_tables.append(hits)
sites = pd.concat(site_tables, ignore_index=True)
assert all(((sites.Guide == g) & (sites.gene == g.split("_")[0]) & (sites.mismatches == 0)).any() for g in private)
best = sites.sort_values("mismatches").drop_duplicates(["Guide", "gene"])
best["private_z"] = [private[g].get(gene, np.nan) for g, gene in zip(best.Guide, best.gene)]
show = best.loc[best.Guide.isin(guide_ids) & (best.gene != MAIN_GENE) & (best.mismatches <= 2) |
                best.Guide.isin(guide_ids) & (best.private_z < -4)].copy()
show.insert(0, "guide", [labels[guide_ids.index(g)] for g in show.Guide])
display(show[["guide", "gene", "chrom", "mismatches", "alignment", "private_z"]]
        .sort_values(["guide", "private_z"]).set_index("guide"))
print("Every guide finds its own target promoter with 0 mismatches (checked above).")

# %% [drivers]
g2 = guide_ids[1]
t = symbols.get_loc(MAIN_GENE)
response_all = pd.DataFrame({g: cells.mean(axis=0) - build_mean for g, cells in zip(labels, G)},
                            index=[p.removeprefix("HALLMARK_") for p in retained])
gene_shift = {g: np.asarray(Y[guide_arr == guide].mean(axis=0)).ravel() - np.asarray(Y[con].mean(axis=0)).ravel()
              for g, guide in zip(labels, guide_ids)}
driver_rows = []
for prog in response_all.g2.abs().sort_values(ascending=False).index[:5]:
    p = programmes.index("HALLMARK_" + prog)
    members = np.flatnonzero(membership[:, p] > 0)
    members = members[members != t]
    scores_p = (sums[:, p] - Y[:, t].toarray().ravel() * membership[t, p]) / len(members)
    scale_p = scores_p[cal].std(ddof=1)
    contribution = pd.Series(gene_shift["g2"][members] / len(members) / scale_p, index=symbols[members])
    top = contribution.abs().sort_values(ascending=False).index[:4]
    driver_rows.append({"programme": prog, "g2": response_all.loc[prog, "g2"],
                        "g1": response_all.loc[prog, "g1"], "g3": response_all.loc[prog, "g3"], "g4": response_all.loc[prog, "g4"],
                        "members": len(members),
                        "largest single-gene contributions to g2": ", ".join(f"{gene} {contribution[gene]:+.3f}" for gene in top)})
display(pd.DataFrame(driver_rows).set_index("programme"))
print(f"g2: {int((response_all.g2 > 0).sum())} of {len(response_all)} programmes are above the control mean; "
      f"mean shift across programmes {response_all.g2.mean():+.3f} (g1 {response_all.g1.mean():+.3f}, "
      f"g3 {response_all.g3.mean():+.3f}, g4 {response_all.g4.mean():+.3f}).")

# %% [removal]
def cotl1_variant(**options):
    groups_v, build_v, eval_v, _, _, Zv = response_data(MAIN_GENE, **options)
    full = experiment_full(MAIN_GENE, [120], groups_v, build_v, eval_v)
    f = full.loc[full.metric == "cosine"]
    out = {}
    var_con = Zv[con].var(axis=0, ddof=1).sum() / len(con)
    for i, cells in enumerate(groups_v):
        observed = cells.mean(axis=0) - build_v
        noise = cells.var(axis=0, ddof=1).sum() / len(cells) + var_con
        out[f"signal {labels[i]}"] = np.sqrt(max((observed ** 2).sum() - noise, 0))
    for i in range(4):
        out[f"same {labels[i]}"] = f.loc[(f.build == i) & (f.ref == i)].value.mean()
    summary = arms(full).query("metric == 'cosine'").iloc[0]
    out["E"], out["pool_gain"] = summary.E, summary.pool_gain
    return out


g2_private_genes = private[g2].index[private[g2].abs() > 5].tolist()
cotl1_private_genes = sorted({gene for guide in guide_ids for gene in private[guide].index[private[guide].abs() > 5]})
removal = pd.DataFrame({
    "notebook 01": cotl1_variant(),
    "depth-adjusted": cotl1_variant(depth_adjust=True),
    "depth-adjusted, g2 private genes removed": cotl1_variant(depth_adjust=True, drop_genes=g2_private_genes),
    "depth-adjusted, all COTL1 private genes removed": cotl1_variant(depth_adjust=True, drop_genes=cotl1_private_genes)}).T
display(removal)
in_programmes = [g for g in g2_private_genes if g in symbols and membership[symbols.get_loc(g)].any()]
print(f"g2 private genes (|z| > 5): {len(g2_private_genes)}; of them scored in Hallmark programmes: {', '.join(in_programmes)}")

# %% [panel_offtarget]
long = []
for guide, z in private.items():
    mm = best.loc[best.Guide == guide].set_index("gene").mismatches
    long.append(pd.DataFrame({"Guide": guide, "gene": z.index, "z": z.to_numpy(),
                              "site": pd.cut(mm.reindex(z.index).fillna(9), [-1, 2, 3, 99],
                                             labels=["0–2 mismatches", "3 mismatches", "no site ≤ 3"])}))
long = pd.concat(long, ignore_index=True)
enrichment = long.groupby("site", observed=True).agg(gene_guide_pairs=("z", "size"),
                                                     share_z_below_4=("z", lambda v: (v < -4).mean()),
                                                     share_z_below_8=("z", lambda v: (v < -8).mean()),
                                                     median_z=("z", "median"))
display(enrichment)

strong = long.loc[long.z < -8].copy()
strong["target"] = strong.Guide.str.split("_").str[0]
strong["guide"] = [f"g{sorted(coverage.Guide[coverage.target == t]).index(g) + 1}" for t, g in zip(strong.target, strong.Guide)]
strong["gene_chrom"] = strong.gene.map(gene_chrom)
strong["target_chrom"] = strong.target.map(gene_chrom)
print(f"{len(strong)} strong private decreases (z < −8) across 64 guides; "
      f"{int((strong.site != 'no site ≤ 3').sum())} have an NGG promoter site with ≤ 3 mismatches; "
      f"{int((strong.gene_chrom == strong.target_chrom).sum())} are on the target's chromosome.")
display(strong.sort_values("z").head(15)[["target", "guide", "gene", "z", "site", "gene_chrom", "target_chrom"]]
        .reset_index(drop=True))

per_guide_private = (long.assign(down=long.z < -5).groupby("Guide").down.sum().rename("private_decreases_z_below_-5")
                     .to_frame().join(design[list(design_cols)].rename(columns=design_cols)))
per_guide_private = per_guide_private.join(guides.set_index("Guide")[["target", "guide", "signal", "cells"]])
display(per_guide_private.sort_values("private_decreases_z_below_-5", ascending=False).head(10)
        [["target", "guide", "cells", "private_decreases_z_below_-5", "promoter_CFD_0.2-1", "on_target_score", "signal"]])

# %% [neighbours]
control_k = group_names.get_loc("CONTROL")
gene_index = pd.Index(genes)
control_var = gene_sq[control_k] - gene_mean[control_k] ** 2
tss_by_gene = tss.groupby("gene").agg(chrom=("chrom", "first"), tss=("tss", "median"))
neighbour_rows = []
for target in PANEL_GENES:
    chrom_t, pos_t = tss_by_gene.loc[target]
    near = tss_by_gene.index[(tss_by_gene.chrom == chrom_t) & ((tss_by_gene.tss - pos_t).abs() <= 100_000)]
    near = [g for g in near if g != target and g in expressed.index and expressed[g]]
    ids = sorted(coverage.Guide[coverage.target == target])
    for gene in near:
        j = gene_index.get_loc(gene)
        z = []
        for guide in ids:
            k = group_names.get_loc(guide)
            var_k = gene_sq[k, j] - gene_mean[k, j] ** 2
            z.append((gene_mean[k, j] - gene_mean[control_k, j]) /
                     np.sqrt(var_k / group_n[k] + control_var[j] / group_n[control_k]))
        if sum(v < -4 for v in z) >= 2:
            neighbour_rows.append({"target": target, "neighbour": gene,
                                   "distance_kb": abs(tss_by_gene.loc[gene, "tss"] - pos_t) / 1000,
                                   **{f"z_g{i + 1}": v for i, v in enumerate(z)}})
neighbours = pd.DataFrame(neighbour_rows)
display(neighbours.set_index(["target", "neighbour"]))

# %% [spacer_pairs]
def longest_shared(a, b):
    def common(x, y):
        best_ = 0
        for i in range(len(x)):
            for j in range(i + best_ + 1, len(x) + 1):
                if x[i:j] in y:
                    best_ = j - i
                else:
                    break
        return best_
    rc = b[::-1].translate(str.maketrans("ACGT", "TGCA"))
    return max(common(a, b), common(a, rc))


pair_rows = []
for target in PANEL_GENES:
    ids = sorted(coverage.Guide[coverage.target == target])
    for i in range(4):
        for j in range(i + 1, 4):
            shared = longest_shared(ids[i].split("_")[1], ids[j].split("_")[1])
            if shared >= 12:
                zi, zj = private[ids[i]], private[ids[j]]
                both = zi.index[(zi < -5) & (zj.reindex(zi.index) < -5)]
                pair_rows.append({"target": target, "pair": f"g{i + 1}–g{j + 1}", "shared_nt": shared,
                                  "shared private decreases (z < −5 in both)": ", ".join(both[:6]) or "—"})
spacer_pairs = pd.DataFrame(pair_rows)
display(spacer_pairs.set_index(["target", "pair"]))

# %% [depth_controls]
controls = np.concatenate([con, eva])
quintile = pd.qcut(log2_umi[controls], 5, labels=[f"Q{i}" for i in range(1, 6)])
depth_table = pd.DataFrame({"median_UMI": pd.Series(meta.total_counts.to_numpy()[controls]).groupby(quintile, observed=True).median(),
                            "mean_programme_score": pd.Series(Z[controls].mean(axis=1)).groupby(quintile, observed=True).mean(),
                            "cells": pd.Series(controls).groupby(quintile, observed=True).size()})
display(depth_table)
slope = np.linalg.lstsq(np.c_[np.ones(len(cal)), log2_umi[cal] - log2_umi[cal].mean()], Z[cal], rcond=None)[0][1]
print(f"Calibration controls: programme score change per doubling of UMI, median {np.median(slope):.2f} "
      f"(range {slope.min():.2f} to {slope.max():.2f}) control SD; all 50 slopes positive: {bool((slope > 0).all())}")

# %% [thinning]
deep = controls[meta.total_counts.to_numpy()[controls] >= 6000]
counts_deep = X[deep].astype(np.float64).tocsr()
keep_p = member_counts - membership[t] >= 10


def programme_scores(counts):
    totals = np.asarray(counts.sum(axis=1)).ravel()
    y = normalise(counts[:, selected], totals)
    s = (y @ sparse.csr_matrix(membership)).toarray()
    s = (s[:, keep_p] - y[:, [t]].toarray() * membership[t, keep_p]) / (member_counts - membership[t])[keep_p]
    scale = ((sums[:, keep_p] - Y[:, [t]].toarray() * membership[t, keep_p]) / (member_counts - membership[t])[keep_p])[cal].std(axis=0, ddof=1)
    return s / scale, totals


rng = np.random.default_rng(np.random.SeedSequence([SEED, 77]))
before, totals_before = programme_scores(counts_deep)
thin_rows = []
for fraction in [0.5, 0.25]:
    thinned = counts_deep.copy()
    thinned.data = rng.binomial(thinned.data.astype(np.int64), fraction).astype(np.float64)
    after, totals_after = programme_scores(thinned)
    change = after - before
    thin_rows.append({"kept_fraction": fraction, "median_UMI_before": np.median(totals_before),
                      "median_UMI_after": np.median(totals_after), "mean_score_change": change.mean(),
                      "change_per_halving": change.mean() / -np.log2(fraction),
                      "programmes_decreasing": f"{int((change.mean(axis=0) < 0).sum())} / {change.shape[1]}"})
display(pd.DataFrame(thin_rows).set_index("kept_fraction"))
print(f"{len(deep)} control cells with at least 6,000 UMI were thinned; the cells and their RNA are the same.")
del counts_deep, X, values, indices
gc.collect()

# %% [depth_guides]
shift_rows = []
control_log2 = np.median(log2_umi[meta.is_control.to_numpy()])
for target in PANEL_GENES:
    G_t, build_t, _, _, ids_t, _ = response_data(target)
    for i, (guide, cells) in enumerate(zip(ids_t, G_t)):
        shift_rows.append({"target": target, "guide": f"g{i + 1}",
                           "log2_UMI_vs_control": np.median(log2_umi[guide_arr == guide]) - control_log2,
                           "mean_programme_shift": (cells.mean(axis=0) - build_t).mean()})
shifts = pd.DataFrame(shift_rows)
rho = shifts[["log2_UMI_vs_control", "mean_programme_shift"]].corr(method="spearman").iloc[0, 1]

adjusted_full = pd.concat([experiment_full(tg, [120], depth_adjust=True) for tg in PANEL_GENES], ignore_index=True)
adjusted_arms = arms(adjusted_full).query("metric == 'cosine'").set_index("target")
depth_compare = pd.DataFrame({"same": panel_arms.same, "same_adj": adjusted_arms.same,
                              "E": panel_arms.E, "E_adj": adjusted_arms.E,
                              "pool_gain": panel_arms.pool_gain, "pool_gain_adj": adjusted_arms.pool_gain})

fig_depth, axes = plt.subplots(1, 2, figsize=(10.5, 4), layout="constrained")
ax = axes[0]
ax.scatter(shifts.log2_UMI_vs_control, shifts.mean_programme_shift, s=18, color="0.5")
for (tg, g), label in {("RPL29", None): "RPL29", ("MPG", "g2"): "MPG g2", ("EPB41L2", "g1"): "EPB41L2 g1",
                       ("COTL1", "g2"): "COTL1 g2", ("CTBP1", "g4"): "CTBP1 g4"}.items():
    sel = (shifts.target == tg) & ((shifts.guide == g) if g else True)
    ax.scatter(shifts.loc[sel, "log2_UMI_vs_control"], shifts.loc[sel, "mean_programme_shift"], s=30)
    ax.annotate(label, (shifts.loc[sel, "log2_UMI_vs_control"].mean(), shifts.loc[sel, "mean_programme_shift"].mean()),
                fontsize=8, xytext=(5, 3), textcoords="offset points")
xs = np.linspace(shifts.log2_UMI_vs_control.min(), shifts.log2_UMI_vs_control.max(), 2)
ax.plot(xs, np.median(slope) * xs, color="tab:blue", linestyle="--", linewidth=1, label="control-cell slope")
ax.axhline(0, color="black", linewidth=0.6); ax.axvline(0, color="black", linewidth=0.6)
ax.set(xlabel="Median log2 UMI of the guide − control", ylabel="Mean shift over all programmes (control SD)",
       title=f"64 guides: shift follows depth (Spearman {rho:.2f})")
ax.legend(frameon=False, fontsize=8)
ax = axes[1]
xpos = np.arange(len(PANEL_GENES))
ax.bar(xpos - 0.2, depth_compare.E, width=0.4, label="notebook 01")
ax.bar(xpos + 0.2, depth_compare.E_adj, width=0.4, label="depth-adjusted")
ax.axhline(0, color="black", linewidth=0.6)
ax.set_xticks(xpos, PANEL_GENES, rotation=90, fontsize=8)
ax.set(ylabel="E = other − same (1 − cosine)", title="E at N = 120 before and after depth adjustment")
ax.legend(frameon=False, fontsize=8)
plt.show()
display(depth_compare)

# %% [null]
null_rows = []
for target in PANEL_GENES:
    G_t, build_t, eval_t, *_ = response_data(target)
    stacked = np.vstack(G_t)
    bounds = np.cumsum([0] + [len(g) for g in G_t])
    for p in range(20):
        order = np.random.default_rng(np.random.SeedSequence([SEED, PANEL_GENES.index(target), 500 + p])).permutation(len(stacked))
        fake = [stacked[order[bounds[i]:bounds[i + 1]]] for i in range(4)]
        a = arms(experiment_full(target, [120], fake, build_t, eval_t)).query("metric == 'cosine'").iloc[0]
        null_rows.append({"target": target, "permutation": p, "E": a.E, "pool_gain": a.pool_gain})
null = pd.DataFrame(null_rows)
null_summary = null.groupby("target").agg(E_null_min=("E", "min"), E_null_max=("E", "max"),
                                          gain_null_min=("pool_gain", "min"), gain_null_max=("pool_gain", "max"))
null_summary = panel_arms[["same", "E", "pool_gain"]].join(null_summary)
null_summary["E_above_null"] = null_summary.E > null_summary.E_null_max
null_summary["gain_above_null"] = null_summary.pool_gain > null_summary.gain_null_max
null_summary["guides_with_signal"] = guides.groupby("target").signal.apply(lambda s: int((s > 0.3).sum()))
display(null_summary)

# %% [mgat4b]
mg = guides.loc[guides.target == "MGAT4B"].set_index("guide")
f = panel_full.loc[(panel_full.target == "MGAT4B") & (panel_full.metric == "cosine")]
mg["other_checked_on_g"] = [f.loc[(f.build >= 0) & (f.build != i) & (f.ref == i)].value.mean() for i in range(4)]
mg["pool3_checked_on_g"] = [f.loc[(f.build == -1) & (f.ref == i)].value.mean() for i in range(4)]
mg["top_private_decreases"] = [", ".join(f"{gene} {v:.0f}" for gene, v in private[g].sort_values().head(4).items())
                               for g in mg.Guide]
display(mg[["cells", "target_log2", "target_detected", "signal", "same_observed", "other_checked_on_g",
            "pool3_checked_on_g", "top_private_decreases"]])
per_repeat = arms(panel_full.loc[panel_full.target == "MGAT4B"].assign(target=panel_full.repeat)).query("metric == 'cosine'")
print(f"MGAT4B pool_gain over the 100 repeats: mean {per_repeat.pool_gain.mean():+.4f}, SD {per_repeat.pool_gain.std():.3f}, "
      f"range {per_repeat.pool_gain.min():+.3f} to {per_repeat.pool_gain.max():+.3f}")

# %% [knockdown]
fig_knockdown, ax = plt.subplots(figsize=(10.5, 3.8), layout="constrained")
for k, target in enumerate(PANEL_GENES):
    rows_t = guides.loc[guides.target == target]
    x = k + np.linspace(-0.27, 0.27, 4)
    ax.errorbar(x, rows_t.target_log2, yerr=[rows_t.target_log2 - rows_t.target_ci_low, rows_t.target_ci_high - rows_t.target_log2],
                fmt="none", ecolor="0.6", linewidth=1)
    ax.scatter(x, rows_t.target_log2, c=[colours[g] for g in rows_t.guide], s=22, zorder=3)
    ax.scatter(k, rows_t.target_log2.median(), marker="_", s=300, color="black", zorder=4)
    ax.text(k, 0.35, f"{rows_t.target_detected_ctrl.iloc[0]:.0%}", ha="center", fontsize=7, color="0.3")
ax.axhline(0, color="black", linewidth=0.6)
ax.set_xticks(range(len(PANEL_GENES)), PANEL_GENES, rotation=90, fontsize=8)
ax.set_ylim(top=0.6)
ax.set(ylabel="log2(target RNA / control)",
       title="Target suppression per guide (g1–g4 coloured, 95% cell bootstrap); black dash = median used in notebook-01 cell 44; "
             "grey % = detection in controls")
ax.title.set_fontsize(9)
plt.show()
spread = guides.groupby("target").target_log2.agg(lambda s: s.max() - s.min()).sort_values(ascending=False)
display(guides.loc[guides.target.isin(spread.index[:4]), ["target", "guide", "target_log2", "target_ci_low", "target_ci_high",
                                                          "target_detected", "target_detected_ctrl"]].set_index(["target", "guide"]))

# %% [summary]
c = cotl1
display(Markdown(f"""
| Question from notebook 01 | Explanation found here | Key numbers (this run) |
|---|---|---|
| Why is COTL1 g2 so strong on the map (cell 28)? | Mostly **not** COTL1 biology: g2 represses other genes (off-target CRISPRi) and its cells are slightly deeper. | signal g2 {c.loc['g2', 'signal']:.2f} vs g1 {c.loc['g1', 'signal']:.2f}, g4 {c.loc['g4', 'signal']:.2f}; g2 private decreases {int((private[g2] < -5).sum())}; 2-mismatch promoter site at TTLL12 (z {private[g2]['TTLL12']:.0f}) |
| Why is `same` ≈ 1 for many genes? | At N = 120 the noise vector is longer than most guide responses; `same` is predicted by signal/noise alone. | r = {r:.3f} over 64 guides; {int((guides.signal == 0).sum())} guides have no detectable signal |
| Why can `other` exceed 1? | Averages of 100 overlapping resamples of the same finite cells; for noise-only guides values scatter around 1. | COTL1 g1↔g2 {pair_matrix.iloc[0, 1]:.3f} |
| Why is MGAT4B `pool_gain` ≈ 0? | Only one guide has a response; nothing is shared, so pooling has nothing to average towards. | gain {panel_arms.loc['MGAT4B', 'pool_gain']:+.4f}; permutation range {null_summary.loc['MGAT4B', 'gain_null_min']:+.3f} to {null_summary.loc['MGAT4B', 'gain_null_max']:+.3f} |
| Why is RPL29 E ≈ 0? | All four guides share a large depth-coupled downward shift (fewer UMI); after depth adjustment `same` rises. | same {depth_compare.loc['RPL29', 'same']:.3f} → {depth_compare.loc['RPL29', 'same_adj']:.3f} |
| Which E values survive? | Depth adjustment removes most of E for EPB41L2, MPG, GNG5, COTL1; PDHA1, STK24, SH3KBP1, CTBP1 keep it. | PDHA1 E {depth_compare.loc['PDHA1', 'E']:.3f} → {depth_compare.loc['PDHA1', 'E_adj']:.3f}; MPG {depth_compare.loc['MPG', 'E']:.3f} → {depth_compare.loc['MPG', 'E_adj']:.3f} |
| Does the median knockdown describe each gene? | No: guides of one target can differ by more than 2 log2 units. | COTL1 g1 {c.loc['g1', 'target_log2']:.2f} vs g4 {c.loc['g4', 'target_log2']:.2f} |
"""))

# %% [save]
run_id = os.environ.get("OGFG_RUN_ID", datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_notebook01_5")
out = ROOT / "results/runs" / run_id
out.mkdir(parents=True, exist_ok=True)
tables = {"guide_signal_noise": guides, "COTL1_per_guide_curves": per_guide, "COTL1_pair_matrix_N120": pair_matrix,
          "COTL1_guides": cotl1, "COTL1_design": design_table, "COTL1_g2_programme_drivers": pd.DataFrame(driver_rows),
          "COTL1_removal_test": removal, "promoter_sites_le3mm": best, "private_site_enrichment": enrichment,
          "strong_private_decreases": strong, "neighbour_repression": neighbours, "per_guide_private": per_guide_private, "spacer_pairs": spacer_pairs,
          "depth_control_quintiles": depth_table, "depth_thinning": pd.DataFrame(thin_rows), "depth_guide_shift": shifts,
          "depth_adjusted_panel": depth_compare, "permutation_null": null, "permutation_null_summary": null_summary,
          "MGAT4B_guides": mg}
for name, table in tables.items():
    table.to_csv(out / f"{name}.csv", index=True)
for name, figure in [("signal_noise", fig_snr), ("COTL1_per_guide_curves", fig_curves),
                     ("depth", fig_depth), ("target_suppression", fig_knockdown)]:
    figure.savefig(out / f"{name}.png", dpi=150)
print("Results:", out.relative_to(ROOT))
