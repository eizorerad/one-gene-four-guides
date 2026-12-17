"""Rebuild the paper figures and per-target table bodies from the supplied CSV exports."""

import csv
import logging
from pathlib import Path
from statistics import median
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

logging.getLogger("fontTools.ttLib.tables._h_e_a_d").setLevel(logging.ERROR)
root = Path(__file__).resolve().parent
for folder in ("tables", "figures"):
    (root / folder).mkdir(exist_ok=True)


def read(name):
    with (root / "data" / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def index(name, key="gene"):
    return {r[key]: r for r in read(name)}


def rows(name, data):
    with (root / "tables" / (name + ".tex")).open("w") as f:
        for rec in data:
            print(" & ".join(map(str, rec)), r"\\", file=f)


def save(fig, name):
    fig.savefig(root / "figures" / (name + ".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "font.size": 9.8,
        "mathtext.fontset": "cm",
        "pdf.fonttype": 42,
        "axes.formatter.use_mathtext": True,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.55,
        "xtick.major.width": 0.55,
        "xtick.major.size": 2.8,
        "ytick.major.size": 0,
        "axes.unicode_minus": False,
        "legend.frameon": False,
        "lines.solid_capstyle": "round",
        "axes.labelpad": 2.8,
    }
)
Q = index("strength")
D = index("direction", "target")
pool = index("pool", "target")
guides = read("guides")
genes = sorted(Q)
kd = {g: [r for r in guides if r["gene"] == g] for g in genes}
hit = {(r["gene"], r["panel"]): r for r in read("expression")}
sig = {g for g in genes if float(Q[g]["p"]) < 0.05 / 16}
ok = {g for g in genes if float(D[g]["same"]) <= 0.75}
assert (len(sig), len(ok), len(sig & ok)) == (9, 4, 3)
assert sum(int(r["cells"]) for r in guides) == 75947
assert all(len(kd[g]) == 4 and int(hit[g, "controls"]["hits"]) == 0 for g in genes)
assert sum(float(pool[g]["delta_mse_k3"]) < 0 for g in genes) == 14
assert {g for g in genes if float(pool[g]["delta_cosine_k3_max"]) < 0} == {
    "CTBP1",
    "PDHA1",
}


def panel(ax, names, lim, ticks, title, xlabel, ylabels=True):
    n = len(names)
    ax.set(ylim=(n - 0.43, -0.57), xlim=lim, xticks=ticks)
    ax.set_yticks(range(n), names if ylabels else [""] * n, fontsize=9.1)
    ax.tick_params(axis="y", pad=5)
    ax.set_title(title, fontsize=10.8, pad=5.5, loc="left")
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", lw=0.38, color=".84")
    ax.set_axisbelow(True)


def pooling():
    order = sorted(genes, key=lambda g: float(pool[g]["delta_cosine_k3"]))
    f, axs = plt.subplots(1, 2, figsize=(6.24, 2.57))
    f.subplots_adjust(left=0.131, right=0.978, bottom=0.242, top=0.951, wspace=0.485)
    for a, labels in zip(axs, (order[:8], order[8:])):
        panel(
            a,
            labels,
            (-0.065, 0.044),
            [-0.06, -0.03, 0, 0.03],
            "",
            r"Change in cosine distance",
        )
        a.xaxis.set_major_formatter(
            FuncFormatter(lambda x, p: "$0$" if x == 0 else "$%.2f$" % x)
        )
        a.axvline(0, color=".32", lw=0.85, ls=(0, (3, 2)))
        for i, g in enumerate(labels):
            lo, pt, hi = [
                float(pool[g]["delta_cosine_k3" + s]) for s in ("_min", "", "_max")
            ]
            ink = "#087566" if hi < 0 else ("#246794" if pt < 0 else "#B74E19")
            a.errorbar(
                pt,
                i,
                xerr=[[pt - lo], [hi - pt]],
                fmt="o",
                color=ink,
                mfc=ink if hi < 0 else "white",
                lw=1.15,
                capsize=2.3,
                markersize=4.6,
                mew=1.1,
            )
    save(f, "pooling")


def make_tables():
    tran = []
    for g in genes:
        n = min(int(x["cells"]) for x in kd[g])
        assert n == int(hit[g, "g1"]["N"])
        tr = pool[g]
        tran.append(
            [
                r"\gene{" + g + "}",
                *[
                    f"${float(tr['delta_cosine_k3' + k]):+.4f}$"
                    for k in ("_min", "", "_max")
                ],
                tr["cosine_better_splits_k3"],
                f"${float(tr['delta_mse_k3']):+.5f}$",
                tr["mse_better_splits_k3"],
            ]
        )
    rows("prediction", tran)
    totals = {r["item"]: int(r["value"]) for r in read("capture")}
    roles = [
        (
            "Targeting guides",
            "cells of the 16 genes",
            "Four guides for each of 16 genes",
        ),
        (
            "Calibration controls",
            "calibration controls",
            "Baseline target RNA and programme scale",
        ),
        (
            "Construction controls",
            "construction controls",
            "Baseline for the first sample",
        ),
        (
            "Evaluation controls",
            "evaluation controls",
            "Baseline for the reference sample",
        ),
    ]
    rows("cells", [(label, f"{totals[key]:,}", role) for label, key, role in roles])
    assert sum(totals[k] for _, k, _ in roles) == 91135
    distances = index("repeatability")
    result = []
    for col in ["K562_Day7", "K562_Day10", "K562_Day14_CRISPRi", "A549_Day7"]:
        line, day = col.split("_")[:2]
        v = [float(r[col]) for r in distances.values() if r[col]]
        result.append([line, day[3:], len(v), sum(x > 0.75 for x in v)])
    rows("captures", result)
    common = [g for g in genes if all(distances[g].values())]
    assert len(common) == 15 and sum(float(D[g]["same"]) > 0.75 for g in common) == 11
    print("Weak agreement by capture:", result)
    print(
        "Sensitivity to cutoff:",
        {x: sum(float(D[g]["same"]) > x for g in genes) for x in (0.70, 0.75, 0.80)},
    )
    print(
        "COTL1 g2 weight by cell count:",
        int(kd["COTL1"][1]["cells"]) / sum(int(x["cells"]) for x in kd["COTL1"]),
    )
    print("Median range:", median(float(Q[g]["spread"]) for g in genes))
    print("Targets with unequal strength and repeatable directions:", sorted(sig & ok))


def notebook_tables():
    """Typeset the validated notebook outputs and check agreement with the other exports."""

    def csv_rows(name):
        with (root / "tables" / (name + ".csv")).open(
            encoding="utf-8", newline=""
        ) as f:
            return list(csv.reader(f))[1:]

    panel = csv_rows("tabS_genes")
    assert len(panel) == 16
    summary = []
    for gene, fewest, most, knockdown, diff, hits, dists, peak in panel:
        changes = [x.strip() for x in hits.split("/")]
        assert changes == [
            format(int(hit[gene, "g%d" % i]["hits"]), ",") for i in range(1, 5)
        ]
        assert (diff == "yes") == (gene in sig)
        assert dists == " / ".join(
            format(float(D[gene][k]), ".3f") for k in ("same", "other")
        )
        label = r"\gene{" + gene + "}" + ("$^{*}$" if gene in sig else "")
        summary.append(
            [
                label,
                fewest + "--" + most,
                "$" + knockdown.replace(" / ", r"\,/\,") + "$",
                *changes,
                dists,
                peak,
            ]
        )
    rows("panel", summary)
    predictors = csv_rows("tab_predictors")
    assert len(predictors) == 5
    names = [
        "Guide position",
        "Design score",
        "Nearby pairs",
        "Other features (8)",
        "CTCF signal",
    ]
    results = []
    for i, (_, tested, val, p, adjusted) in enumerate(predictors):
        estimate = val.replace("ρ", r"\rho").replace(" follow the score", "")
        if i == 3:
            lo, hi = estimate.split(" from ")[1].split(" to ")
            estimate = "$" + lo + "$ to $" + hi + "$"
        elif i != 2:
            estimate = "$" + estimate + "$"
        results.append(
            [names[i], tested, estimate, "$" + p + "$", "$" + adjusted + "$"]
        )
    rows("predictors", results)


if __name__ == "__main__":
    pooling()
    make_tables()
    notebook_tables()
