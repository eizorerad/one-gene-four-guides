"""Shared helpers of the `notebooks/ctcf_external/` series: the 01.6b/01.11 colours and the response panel figure.

The notebooks read only manifested runs; every file is opened after its sha256 sibling matches (`checked`). Figure
text is English in both language copies (the 01.6b rule), so the two copies write byte-identical figures.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LINES = ["A549", "BXPC3", "HAP1", "HT29", "K562", "MCF7"]
MATCHED = ["A549", "HAP1", "K562", "MCF7"]
Q = 0.05
GUIDE_COLORS = {"g1": "tab:blue", "g2": "tab:red", "g3": "tab:green", "g4": "tab:purple"}   # as in 01.6
NS_COLOR, SHARED_COLOR, OPPOSITE_COLOR = "#cfcfcf", "#2b5c8a", "#8c564b"                      # as in 01.6b
PRIVATE_COLOR, FALSE_COLOR = "#e6730b", "#555555"
GUIDE_KIND, PLACEBO_KIND = "#2b5c8a", "#b0b0b0"                                               # as in 01.11
SUPPORT1, SUPPORT2, INK = "#c6dbef", "#2b5c8a", "#111111"


def checked(path: Path, root: Path, ledger: dict) -> Path:
    """Open a file only after its sha256 sibling matches; record what was read."""
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    sibling = path.with_name(path.name + ".sha256")
    assert sibling.read_text().split()[0] == digest, path
    ledger[str(path.relative_to(root))] = digest
    return path


def guide_label(name: str) -> str:
    return "g" + name.rpartition("g")[2]


def classify(log10q: np.ndarray, z: np.ndarray, rows: list[int], placebo: int | None) -> dict:
    """01.6b's tags per guide row: ns, shared (same sign in another guide), opposite, private; placebo hits 'false'."""
    hit = log10q < np.log10(Q)
    sign = np.sign(z)
    tags = {}
    for r in rows:
        others = [o for o in rows if o != r]
        same = np.zeros(hit.shape[1], dtype=bool)
        opp = np.zeros(hit.shape[1], dtype=bool)
        for o in others:
            same |= hit[o] & (sign[o] == sign[r])
            opp |= hit[o] & (sign[o] != sign[r])
        t = np.full(hit.shape[1], "ns", dtype=object)
        t[hit[r] & same] = "shared"
        t[hit[r] & ~same & opp] = "opposite"
        t[hit[r] & ~same & ~opp] = "private"
        tags[r] = t
    if placebo is not None:
        t = np.full(hit.shape[1], "ns", dtype=object)
        t[hit[placebo]] = "false"
        tags[placebo] = t
    return tags


def response_figure(panels: dict, target: str, title: str, x_lim: float = 3.0):
    """Volcano panels of a target's guides and its placebo in one stratum (01.6b's layout and colours)."""
    names = panels["genes"]
    idx = [i for i, t in enumerate(panels["panel_target"]) if t == target]
    labels = [panels["panel_label"][i] for i in idx]
    guide_rows = [i for i, l in zip(idx, labels) if l != "placebo"]
    placebo = next((i for i, l in zip(idx, labels) if l == "placebo"), None)
    tags = classify(panels["log10q"], panels["z"], guide_rows, placebo)
    order = sorted(guide_rows, key=lambda i: guide_label(panels["panel_label"][i])) + ([placebo] if placebo is not None else [])
    fig, axes = plt.subplots(1, len(order), figsize=(2.6 * len(order), 2.8), sharey=True)
    axes = np.atleast_1d(axes)
    t_pos = np.flatnonzero(names == target)
    y_top = max(2.0, min(30.0, float(np.nanmax(-panels["log10q"][order]))))
    colours = {"ns": NS_COLOR, "shared": SHARED_COLOR, "opposite": OPPOSITE_COLOR, "private": PRIVATE_COLOR,
               "false": FALSE_COLOR}
    for ax, i in zip(axes, order):
        x = np.clip(panels["log2fc"][i], -x_lim, x_lim)
        y = np.minimum(-panels["log10q"][i], y_top)
        mask = np.ones(len(names), dtype=bool)
        mask[t_pos] = False
        for name in ["ns", "shared", "opposite", "private", "false"]:
            m = mask & (tags[i] == name)
            ax.scatter(x[m], y[m], s=4 if name == "ns" else 8, color=colours[name], linewidths=0,
                       zorder=2 if name == "ns" else 3, rasterized=True)
        if len(t_pos):
            ax.scatter(x[t_pos], y[t_pos], marker="*", s=80, color=INK, edgecolors="white", linewidths=0.5, zorder=5,
                       clip_on=False)
        ax.axhline(-np.log10(Q), color="0.35", lw=0.6, ls="--", zorder=1)
        ax.axvline(0, color="0.75", lw=0.5, zorder=1)
        ax.set_xlim(-1.04 * x_lim, 1.04 * x_lim)
        ax.set_ylim(-0.03 * y_top, 1.04 * y_top)
        ax.tick_params(labelsize=6)
        hits = tags[i] != "ns"
        down = int((mask & hits & (panels["z"][i] < 0)).sum())
        up = int((mask & hits & (panels["z"][i] > 0)).sum())
        label = panels["panel_label"][i]
        if label == "placebo":
            ax.set_title(f"NT placebo\n{down} down · {up} up", fontsize=7, color="0.25")
            ax.set_facecolor("#f6f6f6")
        else:
            kd = float(panels["log2fc"][i][t_pos][0]) if len(t_pos) else np.nan
            ax.set_title(f"{label}  (target {kd:+.2f})\n{down} down · {up} up", fontsize=7,
                         color=GUIDE_COLORS.get(guide_label(label), INK))
    axes[0].set_ylabel("−log10 q (BH)", fontsize=7)
    axes[len(axes) // 2].set_xlabel("log2 fold change vs depth-matched NT (ratio of mean CP10k)", fontsize=7)
    fig.suptitle(title, fontsize=8)
    fig.tight_layout()
    return fig


def png_bytes(fig) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110)
    plt.close(fig)
    return buffer.getvalue()
