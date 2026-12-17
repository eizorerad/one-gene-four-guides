# %% [setup]
from pathlib import Path
import hashlib
import json
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "config/cohort.yml").exists())
INDEX = json.loads((ROOT / "config/timecourse_runs_v1.json").read_text())
OUT = Path(os.environ["OGFG_NB12_OUT"]) if "OGFG_NB12_OUT" in os.environ else None
CAPTURES = ["K562_Day14_CRISPRi", "K562_Day7", "K562_Day10", "A549_Day7"]
SHORT = {"K562_Day14_CRISPRi": "K562 Day 14", "K562_Day7": "K562 Day 7", "K562_Day10": "K562 Day 10",
         "A549_Day7": "A549 Day 7", "K562_Day4": "K562 Day 4", "K562_Day14_mock_mixed": "Day 14, mixed controls"}
COLOURS = {"K562_Day14_CRISPRi": "black", "K562_Day7": "tab:blue", "K562_Day10": "tab:green", "A549_Day7": "tab:orange",
           "K562_Day4": "0.6", "K562_Day14_mock_mixed": "tab:red"}
CLAIMS = ["Guides of one gene suppress the target differently", "Same-site pairs exist and still differ",
          "Nothing measured explains depth within a gene", "Knockdown depth does not order the response",
          "A visible response can belong to the guide", "For most targets the question is undecidable",
          "Part of the difference is associated with depth",
          "The difference exceeds the common-direction model — for two targets",
          "There is a gene whose four guides agree", "Budget spreading improves direction for two targets",
          "The MSE gain from pooling is averaging", "Within a target the difference is often carried by one guide",
          "In CRISPRko the guides are indistinguishable at this precision"]
plt.rcParams.update({"figure.dpi": 110, "font.size": 9})
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)
pd.set_option("display.precision", 3)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run_dir(key):
    folder = ROOT / INDEX["runs"][key]
    assert sha256(folder / "manifest.json") == INDEX["manifest_sha256"][key], key
    return folder


def table(key, name):
    """A table of a pinned run, read after its checksum is verified."""
    folder = run_dir(key)
    path = folder / name
    assert sha256(path) == (folder / (name + ".sha256")).read_text().split()[0], path
    return pd.read_csv(path)


def save_table(name, frame):
    if OUT is not None:
        frame.to_csv(OUT / f"{name}.csv")


def save_figure(name, fig):
    if OUT is not None:
        fig.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight", metadata={"Software": None})


FACTS = []


def fact(name, value, source):
    FACTS.append({"fact": name, "value": value, "source": source})


for key in INDEX["runs"]:
    manifest = json.loads((ROOT / INDEX["runs"][key] / "manifest.json").read_text())
    assert manifest["status"] == "completed", key
print("Runs:", json.dumps(INDEX["runs"], indent=1))
ANALYSED = [c for c in [*CAPTURES, "K562_Day4", "K562_Day14_mock_mixed"] if c in INDEX["runs"]]

# %% [audit]
summary = table("audit", "capture_summary.csv").set_index("capture")
coverage = table("audit", "cohort_coverage.csv").set_index(["target", "guide"])
# The audit's columns excluded_targets / analysed_targets / targets_part1 / targets_model count COTL1 in the combined
# captures (three of its four guides are CRISPRi-only), although the protocol and the capture runs exclude it there.
# The cohort counts are therefore recomputed from the audited coverage table, over the targets each capture analyses.
smallest = coverage.groupby(level="target").min()
cohort_counts = {}
for capture in summary.index:
    targets = [t for t in smallest.index if capture == "K562_Day14_CRISPRi" or t != "COTL1"]
    cohort_counts[capture] = dict(analysed_targets=len(targets), targets_part1=int((smallest.loc[targets, capture] >= 180).sum()),
                                  targets_model=int((smallest.loc[targets, capture] >= 200).sum()),
                                  smallest_cohort_guide=int(smallest.loc[targets, capture].min()))
summary = summary[["cells", "guides", "control_guides", "control_cells", "cohort_guides_matched", "median_total_counts",
                   "median_genes"]].join(pd.DataFrame(cohort_counts).T)
display(summary)
replicates = table("audit", "replicates.csv")
display(replicates.set_index(["capture", "replicate"]))
print("Cells per cohort guide (rows: 64 guides; columns: captures) — quantiles, then the full table:")
display(coverage.describe().loc[["min", "50%", "max"]].round(0))
display(coverage.astype(int))
depth_ratio = summary.median_total_counts / summary.loc["K562_Day14_CRISPRi", "median_total_counts"]
print("Median UMI per cell relative to Day 14:", depth_ratio.round(2).to_dict())
for capture in summary.index:
    fact(f"depth_ratio_{capture}", round(float(depth_ratio[capture]), 2), "audit capture_summary.csv")
save_table("t1_capture_summary", summary)
save_table("t2_replicates", replicates.set_index(["capture", "replicate"]))
save_table("t3_coverage", coverage)

# %% [bridge]
bridge = table("K562_Day14_CRISPRi", "bridge.csv")
display(bridge)
assert bridge.passed.all()
save_table("t4_bridge", bridge.set_index("check"))

# %% [precision]
part1 = pd.concat([table(c, "part1.csv").assign(capture=c) for c in ANALYSED], ignore_index=True)
verdicts = pd.concat([table(c, "verdicts.csv").assign(capture=c) for c in ANALYSED], ignore_index=True)
same = part1.pivot(index="target", columns="capture", values="same")[[c for c in ANALYSED]]
display(same.style.format("{:.3f}", na_rep="—"))
for capture in summary.index:
    assert (part1.capture == capture).sum() == summary.loc[capture, "analysed_targets"], capture
v1 = verdicts.assign(V1=verdicts.V1.astype(str)).groupby("capture").V1.apply(lambda s: f"{(s == 'True').sum()} of {(s != 'unavailable').sum()}")
print("Targets with same > 0.75 (V1):", v1.to_dict())
common = [t for t in same.index if t != "COTL1"]
for capture in ANALYSED:
    fact(f"V1_{capture}", int((verdicts.loc[verdicts.capture == capture, "V1"].astype(str) == "True").sum()), f"{capture} verdicts.csv")
    if capture != "K562_Day14_CRISPRi":
        higher = int((same.loc[common, capture] > same.loc[common, "K562_Day14_CRISPRi"]).sum())
        fact(f"same_above_day14_{capture}", higher, f"{capture} part1.csv")
        print(f"{SHORT[capture]}: same higher than at Day 14 for {higher} of {len(common)} targets")
save_table("t5_same", same)
fig, ax = plt.subplots(figsize=(8.6, 4.6))
order = same["K562_Day14_CRISPRi"].sort_values().index
y = np.arange(len(order))
for i, capture in enumerate(c for c in ANALYSED if c != "K562_Day14_mock_mixed"):
    ax.scatter(same.loc[order, capture], y + (i - 2) * 0.12, s=20, color=COLOURS[capture], label=SHORT[capture],
               marker="D" if capture == "K562_Day14_CRISPRi" else "o")
ax.axvline(0.75, color="0.5", linestyle="--", linewidth=1)
ax.set(yticks=y, yticklabels=order, xlabel="same: 1 − cosine between two disjoint samples of one guide (N = 120, 60 reference)",
       title="Precision of one guide in each capture (higher = noisier); dashed: 0.75; COTL1 not analysed outside Day 14")
ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
plt.show()
save_figure("f1_same", fig)

# %% [model]
def grid(column):
    return verdicts.pivot(index="target", columns="capture", values=column)[[c for c in ANALYSED]]


envelope, gap = grid("envelope"), grid("same_gap")
print("Splits (of 20) with observed E above the highest model upper bound (original_norms):")
display(envelope)
print("Median same gap (observed − model); V2* requires |gap| < 0.015:")
display(gap.style.format("{:+.3f}", na_rep="—"))
display(grid("V2*"))
for capture in ANALYSED:
    v = verdicts.loc[verdicts.capture == capture].set_index("target")
    v2 = sorted(v.index[v.V2.astype(str) == "True"])
    v2star = sorted(v.index[v["V2*"].astype(str) == "True"])
    fact(f"V2_{capture}", len(v2), f"{capture} verdicts.csv")
    fact(f"V2star_{capture}", len(v2star), f"{capture} verdicts.csv")
    print(f"{SHORT[capture]}: V2 {v2}; V2* {v2star}")
save_table("t6_envelope", envelope)
save_table("t7_same_gap", gap)

# %% [transfer]
better3, better2 = grid("dcos_k3_better"), grid("dcos_k2_better")
print("Splits (of 20) in which three source guides beat one (V3 needs 20):")
display(better3)
print("Splits (of 20) in which two source guides beat one:")
display(better2)
for capture in ANALYSED:
    v = verdicts.loc[verdicts.capture == capture].set_index("target")
    v3 = sorted(v.index[v.V3.astype(str) == "True"])
    fact(f"V3_{capture}", len(v3), f"{capture} verdicts.csv")
    print(f"{SHORT[capture]}: V3 {v3}")
save_table("t8_transfer_k3", better3)
save_table("t9_transfer_k2", better2)
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6), sharey=True)
for ax, frame, title in [(axes[0], envelope, "a  envelope: splits above every model range"),
                         (axes[1], better3, "b  transfer: splits where 3 guides beat 1")]:
    values = frame.to_numpy(float)
    ax.imshow(np.nan_to_num(values, nan=-1), cmap="Greys", vmin=0, vmax=20, aspect="auto")
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, "—" if np.isnan(value) else f"{value:.0f}", ha="center", va="center", fontsize=7,
                color="white" if value >= 14 else "black", weight="bold" if value >= 20 else "normal")
    ax.set_xticks(range(frame.shape[1]), [SHORT[c] for c in frame.columns], rotation=30, ha="right")
    ax.set_title(title, fontsize=9)
axes[0].set_yticks(range(len(envelope)), envelope.index)
plt.tight_layout()
plt.show()
save_figure("f2_envelope_transfer", fig)

# %% [knockdown]
het = pd.concat([table(c, "heterogeneity.csv").assign(capture=c) for c in ANALYSED if c != "K562_Day14_mock_mixed"], ignore_index=True)
kd = pd.concat([table(c, "knockdown.csv").assign(capture=c) for c in ANALYSED if c != "K562_Day14_mock_mixed"], ignore_index=True)
pairs = pd.concat([table(c, "same_site_pairs.csv").assign(capture=c) for c in ANALYSED if c != "K562_Day14_mock_mixed"], ignore_index=True)
heterogeneous = het.pivot(index="gene", columns="capture", values="heterogeneous")
informative = het.pivot(index="gene", columns="capture", values="informative")
print("Cochran Q across the four guides, p < 0.05/16 (heterogeneous); genes with target detection < 10% are not informative:")
display(heterogeneous.where(informative.astype(bool), "not informative"))
separated = pairs.pivot_table(index=["gene", "guide_a", "guide_b"], columns="capture", values="z")
print("The 13 same-site pairs: z of the depth difference (|z| > 2 = separated):")
display(separated.style.format("{:+.1f}", na_rep="—"))
reference = sorted(het.loc[(het.capture == "K562_Day14_CRISPRi") & het.informative.astype(bool) & het.heterogeneous.astype(bool)
                          & (het.gene != "COTL1"), "gene"])
assert reference == ["GNG5", "IFT25", "MPG", "NDUFV2", "PDHA1", "RPL29", "TMED4", "TMSB10"], reference   # the protocol's set
day14_pairs = separated.index[separated["K562_Day14_CRISPRi"].abs() > 2]
print("Reference genes (heterogeneous at Day 14, without COTL1):", reference)
for capture in [c for c in CAPTURES if c != "K562_Day14_CRISPRi" and c in ANALYSED] + ["K562_Day4"] * ("K562_Day4" in ANALYSED):
    h = het.loc[het.capture == capture].set_index("gene")
    informative_genes = set(h.index[h.informative.astype(bool)])
    held = [g for g in reference if g in informative_genes and bool(h.loc[g, "heterogeneous"])]
    usable = pairs.loc[(pairs.capture == capture) & pairs.available.astype(bool) & pairs.gene.isin(informative_genes)]
    recurring = [p for p in day14_pairs if abs(separated.loc[p, capture]) > 2
                 and np.sign(separated.loc[p, capture]) == np.sign(separated.loc[p, "K562_Day14_CRISPRi"])]
    fact(f"reference_heterogeneous_{capture}", len(held), f"{capture} heterogeneity.csv")
    fact(f"reference_informative_{capture}", sum(g in informative_genes for g in reference), f"{capture} heterogeneity.csv")
    fact(f"heterogeneous_all_{capture}", int((h.informative.astype(bool) & h.heterogeneous.astype(bool)).sum()),
         f"{capture} heterogeneity.csv")
    fact(f"informative_all_{capture}", len(informative_genes), f"{capture} heterogeneity.csv")
    fact(f"pairs_separated_{capture}", int(usable.separated.astype(bool).sum()), f"{capture} same_site_pairs.csv")
    fact(f"pairs_assessable_{capture}", len(usable), f"{capture} same_site_pairs.csv")
    fact(f"day14_pairs_recurring_{capture}", len(recurring), f"{capture} same_site_pairs.csv")
    print(f"{SHORT[capture]}: {len(held)} reference genes heterogeneous; {int(usable.separated.astype(bool).sum())} of "
          f"{len(usable)} assessable pairs separated; of the {len(day14_pairs)} pairs separated at Day 14, "
          f"{len(recurring)} separated again with the same sign: {[' '.join(p) for p in recurring]}")
save_table("t10_heterogeneous", heterogeneous.where(informative.astype(bool), "not informative"))
save_table("t11_same_site_z", separated)
fig, ax = plt.subplots(figsize=(10.5, 4.2))
genes = sorted(kd.gene.unique())
for j, capture in enumerate(c for c in ANALYSED if c != "K562_Day14_mock_mixed"):
    sub = kd.loc[kd.capture == capture]
    for k, gene in enumerate(genes):
        g = sub.loc[sub.gene == gene]
        x = k + (j - 2) * 0.18 + np.linspace(-0.05, 0.05, len(g))
        ax.scatter(x, g.kd, s=9, color=COLOURS[capture], label=SHORT[capture] if k == 0 else None)
ax.axhline(0, color="black", linewidth=0.6)
ax.set_xticks(range(len(genes)), genes, rotation=90, fontsize=8)
ax.set(ylabel="log2(target RNA / calibration controls)", title="Knockdown of the four guides of every target, per capture")
ax.legend(fontsize=7, frameon=False, ncol=4)
plt.tight_layout()
plt.show()
save_figure("f3_knockdown", fig)

# %% [private]
private = pd.concat([table(c, "private_z.csv").assign(capture=c) for c in ANALYSED], ignore_index=True)
display(private.set_index(["capture", "gene"]).style.format("{:.1f}", na_rep="—"))
save_table("t12_private_z", private.set_index(["capture", "gene"]))

# %% [depth]
shift = pd.concat([table(c, "depth_shift.csv").assign(capture=c) for c in ANALYSED], ignore_index=True)
rho = shift.groupby("capture").apply(lambda g: g[["log2_UMI_vs_control", "mean_programme_shift"]].corr(method="spearman").iloc[0, 1],
                                     include_groups=False).rename("spearman")
display(rho.to_frame())
save_table("t13_depth_rho", rho.to_frame())

# %% [mock]
if "K562_Day14_mock_mixed" in ANALYSED:
    compare = verdicts.loc[verdicts.capture.isin(["K562_Day14_CRISPRi", "K562_Day14_mock_mixed"])].pivot(
        index="target", columns="capture", values=["same", "E", "envelope", "V2*", "V3"])
    display(compare)
    save_table("t14_mock", compare)
    lower = int((same.loc[:, "K562_Day14_mock_mixed"] < same.loc[:, "K562_Day14_CRISPRi"]).sum())
    fact("mock_same_lower", lower, "mock and Day-14 part1.csv")
    print(f"Mixed controls at Day 14: same lower than with CRISPRi controls for {lower} of {len(same)} targets")

# Medians over the 15 targets analysed in every capture: one guide's precision (same), two guides' disagreement (other),
# their difference E, and the per-guide mean programme shift of section 8 (a crude index of an offset shared by all guides).
common = [t for t in same.index if t != "COTL1"]
medians = pd.DataFrame({capture: {
    "same": part1.loc[(part1.capture == capture) & part1.target.isin(common), "same"].median(),
    "other": part1.loc[(part1.capture == capture) & part1.target.isin(common), "other"].median(),
    "E": part1.loc[(part1.capture == capture) & part1.target.isin(common), "E"].median(),
    "mean_programme_shift": shift.loc[(shift.capture == capture) & shift.target.isin(common), "mean_programme_shift"].median()}
    for capture in ANALYSED}).T
display(medians.style.format("{:+.3f}"))
save_table("t17_capture_medians", medians)

# %% [day4]
if "K562_Day4" in ANALYSED:
    day4 = verdicts.loc[verdicts.capture == "K562_Day4"].set_index("target")
    display(day4[["same", "E", "envelope", "same_gap", "dcos_k3_better", "V1", "V2*", "V3"]])
    save_table("t15_day4", day4)
    kd_median = kd.groupby(["capture", "gene"]).kd.median().unstack("capture")
    genes15 = [g for g in kd_median.index if g != "COTL1"]
    weaker = int((kd_median.loc[genes15, "K562_Day4"] > kd_median.loc[genes15, "K562_Day14_CRISPRi"]).sum())
    fact("day4_weaker_knockdown", weaker, "Day-4 and Day-14 knockdown.csv")
    print(f"Median knockdown over the four guides weaker (closer to 0) at Day 4 than at Day 14 for {weaker} of {len(genes15)} targets")

# %% [matrix]
columns = {}
for capture in ["K562_Day7", "K562_Day10", "A549_Day7"]:
    if capture in ANALYSED:
        col = table(capture, "capture_column.csv").set_index("row")
        columns[SHORT[capture]] = [col.loc[i, "cell"] for i in range(1, 14)]
        columns[SHORT[capture] + " rule"] = [col.loc[i, "rule"] for i in range(1, 14)]
    else:
        columns[SHORT[capture]] = ["not done"] * 13
matrix = pd.DataFrame(columns, index=pd.Index(CLAIMS, name="claim"))
display(matrix[[c for c in matrix.columns if not c.endswith(" rule")]])
display(matrix[[c for c in matrix.columns if c.endswith(" rule")]])
save_table("t16_matrix_captures", matrix)
for capture in ["K562_Day7", "K562_Day10", "A549_Day7"]:
    if capture in ANALYSED:
        others = json.loads((run_dir(capture) / "manifest.json").read_text())["others_reaching"]
        print(f"{SHORT[capture]}: other targets reaching V2* {others['V2_star_other']}, V3 {others['V3_other']}")
for capture in ANALYSED:
    fact(f"dominant_{capture}", int((grid("dominant")[capture].astype(str) == "True").sum()), f"{capture} verdicts.csv")
dominant = grid("dominant_guide").where(grid("dominant").astype(str) != "unavailable", "—")
ratio = grid("dominant_ratio").apply(pd.to_numeric, errors="coerce")
print("Dominant guide and dominant-guide ratio R_t per capture (R_t > 4 counts for claim 12):")
display(dominant.astype(str) + ratio.map(lambda r: "" if np.isnan(r) else f"  {r:.1f}"))
save_table("t18_dominant", pd.concat({"guide": dominant, "ratio": ratio}, axis=1))

# %% [save]
facts = pd.DataFrame(FACTS, columns=["fact", "value", "source"])
save_table("facts", facts.set_index("fact"))
print(f"{len(facts)} facts saved for the prose audit.")
