# %% [setup]
from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from IPython.display import display

from ogfg.run_record import verify_manifest

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "config/cohort.yml").exists())
SPEC = json.loads((ROOT / "scripts/ms/ms09/spec.json").read_text())
RUN = {key: ROOT / "results/runs" / name for key, name in SPEC["runs"].items()}
for key, folder in RUN.items():
    verify_manifest(folder / "manifest.json")          # status completed, every output hash checked
OUT = ROOT / "results/runs" / os.environ.get("OGFG_RUN_ID", "scratch_ms09")
OUT.mkdir(parents=True, exist_ok=True)
INK, MUTED, LIGHT, BLUE, ORANGE, GREEN = "#0b0b0b", "#898781", "#c3c2b7", "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 110, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK})
pd.set_option("display.max_columns", 30)
pd.set_option("display.precision", 4)
pd.set_option("display.width", 200)
PARAMETERS = {}


def save(fig, name):
    fig.savefig(OUT / name, metadata={"Software": None}, bbox_inches="tight")
    plt.show()


def table(key, name, **kw):
    return pd.read_csv(RUN[key] / name, **kw)


panel = json.loads((RUN["recurrence"] / "panel.json").read_text())
genes = table("recurrence", "genes.csv")
primary = genes[genes.variant == "primary"]
print(f"{panel['genes']} genes with at least two eligible strata; {int(primary.strata.sum())} (gene, stratum) units "
      f"in the panel; statistics T1 (N1), T2a (N2a), T2d (N2x, exploratory)")
display(primary.strata.describe().to_frame("strata per gene").T)

# %% [f4]
rows = []
for name, v in panel["depth_reading"].items():
    raw = panel["f4_raw"][name]
    rows.append(dict(test=name, genes=raw.get("genes"), p_iut=v["p_iut_primary"], p_holm=v["p_holm_primary"],
                     rejects=v["rejects_primary"], p_iut_depth=v["p_iut_depth"], p_holm_depth=v["p_holm_depth"],
                     rejects_depth=v["rejects_depth"], category=v["category"]))
f4 = pd.DataFrame(rows).set_index("test")
display(f4)
print("F4 is the confirmatory family: Holm over the intersection-union p of N1, N2a, N2a-KD and N3 in the primary "
      "representation (protocol §7.3). The depth-adjusted columns are decision 102's reporting counterpart, not a "
      "second test; N2a-KD is identical there because knockdown triples do not depend on the programme "
      "representation.")
PARAMETERS["F4"] = {k: {kk: vv for kk, vv in v.items()} for k, v in panel["depth_reading"].items()}

# %% [panel_statistics]
rows = []
for variant, entry in panel["panel"].items():
    for stat in ("T1", "T2a", "T2d", "N3_T1"):
        v = entry.get(stat)
        if not v or not v.get("genes"):
            continue
        rows.append(dict(variant=variant, statistic=stat, genes=v["genes"], obs=v.get("obs"),
                         null_mean=v.get("null_mean"), null_sd=v.get("null_sd"), p=v.get("p"),
                         p_flip=v.get("p_flip"), p_iut=v.get("p_iut")))
stats_table = pd.DataFrame(rows).set_index(["statistic", "variant"]).sort_index()
display(stats_table)
PARAMETERS["panel"] = stats_table.reset_index().to_dict(orient="records")

# %% [fig_panel]
order = ["primary", "depth", "b60_strata", "stimulus_dropped", "rep1_only", "rep2_only", "replicate_balanced",
         "unwhitened", "within_guide_cov", "without_flagged", "common_membership"]
present = [v for v in order if v in panel["panel"]]
fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.2), sharey=True, layout="constrained")
for ax, stat in zip(axes, ["T1", "T2a", "T2d"]):
    values, errors, labels = [], [], []
    for variant in present:
        v = panel["panel"][variant].get(stat)
        if not v or not v.get("genes"):
            continue
        values.append(v["obs"])
        errors.append(v.get("null_sd") or 0.0)
        labels.append(variant)
    ax.bar(range(len(values)), values, color=[INK if l == "primary" else LIGHT for l in labels])
    ax.errorbar(range(len(values)), [0] * len(values), yerr=2 * np.array(errors), fmt="none", ecolor=ORANGE, lw=1.2)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(len(labels)), labels, rotation=60, ha="right", fontsize=6)
    ax.set_title(f"{stat}: panel mean against 2 null SD (orange)", fontsize=8)
axes[0].set_ylabel("panel statistic (mean over genes)")
fig.suptitle("The recurrence statistics in every variant of §7.4 (the primary variant in black; the orange bar is "
             "twice the pairing null's SD)", x=0.01, ha="left", fontsize=9)
save(fig, "ms09_fig1_panel.png")

# %% [classes]
rows = []
for name, label in (("DLSP", "same pathway, different line"), ("BD", "both different"), ("K562", "K562 only")):
    for stat in ("T1", "T2a", "T2d"):
        v = panel["panel"]["primary"].get(f"{name}_{stat}")
        if v and v.get("genes"):
            rows.append(dict(pairs=label, statistic=stat, genes=v["genes"], obs=v["obs"], p_iut=v.get("p_iut")))
classes = pd.DataFrame(rows).pivot(index="pairs", columns="statistic", values=["genes", "obs", "p_iut"])
display(classes)
n3 = panel["panel"]["primary"]["N3_T1"]
print(f"N3 (same line, different pathway) uses {n3['genes']} genes; the classes above rest on different gene sets "
      f"and are printed descriptively — no difference test is applied between them (§7.3).")
PARAMETERS["classes"] = rows

# %% [f5]
f5 = table("recurrence", "f5_genes.csv")
if len(f5):
    f5 = f5.sort_values("T2d_p_iut")
    display(f5[["target", "strata", "T2d_obs", "T2d_pairs", "T2d_p", "T2d_p_flip", "T2d_p_iut", "q_bh", "q_by",
                "T2d_p_iut_depth"]].head(12).reset_index(drop=True))
    print(f"F5 (exploratory): {len(f5)} genes with >= 8 strata; smallest BH q {f5.q_bh.min():.3f}, "
          f"{int((f5.q_bh <= 0.05).sum())} genes at BH 0.05 and {int((f5.q_by <= 0.05).sum())} at BY")
PARAMETERS["F5"] = f5.to_dict(orient="records") if len(f5) else []

# %% [planted]
planted = table("planted", "planted_summary.csv")
display(planted)
base = planted[planted.recipe == "baseline"]
print(f"Protocol §7.5, descriptive. The rate below is the share of **gene**-simulations in which T2d's "
      f"intersection-union p reaches 0.05 — a per-gene rejection frequency, not the power of the panel test, which "
      f"this simulation never forms (consultation 111, point 6). With one pairing permutation per stratum and no "
      f"planted residual it is {float(base.t2d_reject_rate_per_gene.iloc[0]):.3f}; F5 recovery is computed over the "
      f"complete family of {int(planted.f5_family.dropna().iloc[0])} genes with >= 8 strata.")
PARAMETERS["planted"] = planted.to_dict(orient="records")

# %% [fig_planted]
fig, ax = plt.subplots(figsize=(6.0, 3.4), layout="constrained")
for recipe, colour in (("widespread", BLUE), ("sparse", ORANGE)):
    g = planted[planted.recipe == recipe].sort_values("lam")
    ax.plot(g.lam, g.t2d_reject_rate_per_gene, "o-", color=colour, label=f"{recipe} (T2d per gene)")
    ax.plot(g.lam, g.f5_recovery, "o--", color=colour, alpha=0.5, label=f"{recipe} (F5 recovery)")
base_rate = float(planted[planted.recipe == "baseline"].t2d_reject_rate_per_gene.iloc[0])
ax.axhline(base_rate, color=MUTED, lw=0.8, ls=":")
ax.annotate(f"baseline {base_rate:.3f}", (0.02, base_rate), xytext=(0, 4), textcoords="offset points", fontsize=7)
ax.set_xlabel("planted amplitude lambda (in whitened noise lengths)")
ax.set_ylabel("share of gene-simulations reaching 0.05")
ax.legend(fontsize=7, frameon=False)
ax.set_title("What a planted recurrent residual would have to look like to be seen", fontsize=9)
save(fig, "ms09_fig2_planted.png")

# %% [illustrations]
rule = primary[primary.strata >= 8].sort_values(["T2d_p_iut", "T2d_obs"], ascending=[True, False])
if len(rule):
    smallest = rule.iloc[0]                                   # smallest p, ties: the largest value (§8)
    by_value = rule.sort_values("T2d_obs").reset_index(drop=True)
    median = by_value.iloc[(len(by_value) - 1) // 2]          # the median value, lower median for an even count
    print(f"§8 illustrations: smallest T2d intersection-union p — {smallest.target} "
          f"(p {smallest.T2d_p_iut:.4f}, {int(smallest.strata)} strata); median — {median.target} "
          f"(p {median.T2d_p_iut:.4f}, {int(median.strata)} strata). Both are result-selected illustrations.")
    display(primary[primary.target.isin([smallest.target, median.target])]
            [["target", "strata", "T1_obs", "T1_p_iut", "T2a_obs", "T2a_p_iut", "T2d_obs", "T2d_p_iut"]]
            .reset_index(drop=True))
    PARAMETERS["illustrations"] = dict(smallest=smallest.target, median=median.target)

# %% [save]
(OUT / "parameters.json").write_text(json.dumps(PARAMETERS, indent=2, sort_keys=True, default=str) + "\n")
print(sorted(p.name for p in OUT.iterdir()))
