# %% [setup]
from pathlib import Path
from datetime import datetime, timezone
import gc
import os

import numpy as np
import pandas as pd
from scipy import sparse, stats
import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from IPython.display import display, Markdown

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
            if (p / "config/cohort.yml").exists())
DATA = ROOT / "data/interim/K562_Day14_CRISPRi"
RAW = ROOT / "data/raw"
NB01_RUN = ROOT / "results/runs/20260909T062126Z_notebook01"
SEED, N_REF = 20260908, 60
MAIN_GENE = "COTL1"
LABELS = ["g1", "g2", "g3", "g4"]

# Один смысл — один цвет во всех рисунках.
CONTROL_COLOR = "#898781"      # контроли construction: от их среднего отсчитывается ноль карты
CALIBRATION_COLOR = "#1baf7a"  # контроли calibration: по ним меряется «линейка» программ
GUIDE_COLOR = "#2a78d6"        # клетки одной guide
MARK_COLOR = "#eb6834"         # программа или ген, за которыми мы следим
UNUSED_COLOR = "#c3c2b7"       # клетки и гены, которые в карту не входят
DARK = "#52514e"               # нейтральные столбцы
INK = "#0b0b0b"

plt.style.use("default")
plt.rcParams.update({"figure.dpi": 110, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
pd.set_option("display.max_columns", 16)
pd.set_option("display.precision", 3)
pd.set_option("display.width", 160)

# %% [load]
meta = pd.read_csv(DATA / "cells.csv")
genes = pd.read_csv(DATA / "genes_all.csv")["gene"]
coverage = (meta.loc[~meta.is_control].groupby(["target", "Guide"])
            .size().rename("cells").reset_index())
panel = coverage.groupby("target").agg(guides=("Guide", "size"), min_cells=("cells", "min"))
PANEL_GENES = panel.index[panel.guides == 4].tolist()
assert len(PANEL_GENES) == 16

# Те же три части контролей, что в ноутбуке 01.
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
print(f"{X.shape[0]:,} клеток × {X.shape[1]:,} генов; контрольные части "
      f"calibration / construction / evaluation: {len(cal):,} / {len(con):,} / {len(eva):,}")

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
counts = X[:, selected].copy()          # сырые UMI тех же генов
detection = np.asarray(counts[cal].getnnz(axis=0)).ravel() / len(cal)
measurable = detection >= 0.01

Y = counts.astype(np.float32)
Y = sparse.diags(10_000 / meta.total_counts.to_numpy()) @ Y
Y.data = np.log1p(Y.data)
Y = Y.astype(np.float32).tocsr()
del X, values, indices
gc.collect()

programmes = sorted(hallmark)
membership = np.array([[g in hallmark[p] and measurable[i] for p in programmes]
                       for i, g in enumerate(symbols)], dtype=np.float32)
member_counts = membership.sum(axis=0)
sums = (Y @ sparse.csr_matrix(membership)).toarray()
target_y = pd.DataFrame(Y[:, symbols.get_indexer(targets)].toarray(), columns=targets)
print(f"Генов Hallmark и мишеней в матрице: {len(symbols):,}; измеряемых: {measurable.sum():,}.")

# %% [map_functions]
def response_data(target):
    """Как в ноутбуке 01: scores без мишени, в единицах SD калибровочных контролей."""
    t = symbols.get_loc(target)
    n_members = member_counts - membership[t]
    keep = n_members >= 10
    corrected = sums[:, keep] - target_y[target].to_numpy()[:, None] * membership[t, keep]
    scores = corrected / n_members[keep]
    scale = scores[cal].std(axis=0, ddof=1)
    valid = np.isfinite(scale) & (scale > 0)
    return {"scores": scores[:, valid], "scale": scale[valid], "Z": scores[:, valid] / scale[valid],
            "names": np.array(programmes)[keep][valid], "n_members": n_members[keep][valid],
            "ids": sorted(meta.loc[meta.target == target, "Guide"].unique())}


def split_guides(groups, gene_number, repeat, n_ref=N_REF):
    """Как в ноутбуке 01: у каждой guide откладываем n_ref случайных клеток."""
    available, reserved = [], []
    for i, group in enumerate(groups):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, gene_number, repeat, i]))
        order = rng.permutation(len(group))
        reserved.append(order[:n_ref])
        available.append(order[n_ref:])
    return available, reserved


def build_map(target):
    """Карта ноутбука 01 для одной мишени и номера клеток, из которых собран каждый столбец."""
    result = response_data(target)
    guide_cells = [np.flatnonzero(guide_arr == guide) for guide in result["ids"]]
    groups = [result["Z"][cells] for cells in guide_cells]
    available, reserved = split_guides(groups, PANEL_GENES.index(target), 0)
    control_build = result["Z"][con].mean(axis=0)
    response = np.vstack([group[idx].mean(axis=0) - control_build
                          for group, idx in zip(groups, available)])
    result["map"] = pd.DataFrame(response.T, index=result["names"], columns=LABELS)
    result["map_cells"] = [cells[idx] for cells, idx in zip(guide_cells, available)]
    result["held_out"] = [cells[idx] for cells, idx in zip(guide_cells, reserved)]
    result["control_build"] = control_build
    return result


def short(name):
    return name.removeprefix("HALLMARK_").replace("_", " ")


def follow_programme(table):
    """Программа с наибольшим по модулю средним значением карты по четырём guides."""
    return table.mean(axis=1).abs().idxmax()


def draw_map(table, title, ax, follow=None, limit=None, labels=True):
    """Карта как в ячейке 27 ноутбука 01; программу follow обводим рамкой."""
    limit = np.abs(table.to_numpy()).max() if limit is None else limit
    image = ax.imshow(table.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set_xticks(range(table.shape[1]), table.columns)
    ax.set_yticks(range(len(table)), [short(p) for p in table.index] if labels else [], fontsize=8)
    ax.set(title=title, xlabel="Guide")
    if follow is not None:
        row = list(table.index).index(follow)
        ax.add_patch(Rectangle((-0.5, row - 0.5), table.shape[1], 1, fill=False,
                               edgecolor=MARK_COLOR, linewidth=2.4))
        if labels:
            ax.get_yticklabels()[row].set_fontweight("bold")
    return image
