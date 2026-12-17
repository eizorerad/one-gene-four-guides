"""C2's calibration generator: guide-to-control vectors with the REAL Mixscale layout and its dependence.

Consultations 205-207 required the admission calibration to carry what the guide-level Gaussian rounds did not:
the real availability graph, heterogeneous cell counts, depth, and **one NT anchor per stratum shared by every
guide of every gene in that stratum**. This module generates, for a panel, the vector `X[g][s, i]` = mean
programme score of guide i of gene g in stratum s minus the mean of that stratum's NT construction pool, in
programme-SD units, from:

* the planted signal (supplied by the caller: strength, gene directions, any departure or own direction);
* **guide-mean noise** with covariance `Sigma / n_cells(g, s, i)`, using each guide's real cell count. At
  n >= 100 (the minimum in the layout) a mean of cells is Gaussian to a good approximation, so the mean is drawn
  directly; heavy-tailed cell noise would change this only through its covariance, which is the parameter;
* **the shared NT anchor**: one draw of `Sigma / n_NT(s)` per stratum, SUBTRACTED from every guide of every gene
  observed in that stratum - the dependence across guides and genes that consultation 206 found missing;
* **depth**: the series' measured law L7, every programme moving by `depth_slope` SD per log2 unit of depth
  (-0.743 per halving: a guide shallower than its NT pool shifts DOWN), applied to each guide's real median log2 UMI
  minus its stratum's NT median. (The sign was reversed until 2026-10-27; consultation 208.) Guides that are sequenced shallower recur as such across strata wherever the real data say so.

Read from the layout run and the Class-W preparation run, DESIGN AND TECHNICAL KEYS ONLY: membership, cell
counts, median depths, NT pool sizes and NT median depth - never a programme score of any targeted cell and
never `kd`. The programme covariance `Sigma` and the scale of the planted responses are parameters: where they
come from is a protocol question (consultation 208), not settled here.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "config/cohort.yml").exists())
LAYOUT = "results/runs/20261026T111415Z_p4_c2_layout/layout.csv"
STRATA_NT = "results/runs/20261023T165524Z_ms_classw_prepare/strata_nt.csv"
DEPTH_SLOPE_PER_LOG2 = 0.743          # L7: thinning moves every programme by -0.743 SD per halving


class Layout:
    """The real panel: per gene, its strata (sorted), per (stratum, guide) cell counts and depth offsets."""

    def __init__(self, root=ROOT):
        lay = pd.read_csv(root / LAYOUT, usecols=["target", "stratum", "guide_number", "cells", "median_log2_umi"])
        nt = pd.read_csv(root / STRATA_NT, usecols=["line", "pathway", "nt_median_log2_umi", "construction"])
        nt["stratum"] = nt.line + "_" + nt.pathway
        self.strata = sorted(nt.stratum)
        index = {s: j for j, s in enumerate(self.strata)}
        self.n_nt = nt.set_index("stratum").loc[self.strata, "construction"].to_numpy(float)
        nt_depth = nt.set_index("stratum").nt_median_log2_umi
        self.genes, self.stratum_idx, self.cells, self.depth = [], [], [], []
        for gene, df in lay.groupby("target", sort=True):
            df = df.sort_values(["stratum", "guide_number"])
            strata = sorted(df.stratum.unique())
            block = df.set_index(["stratum", "guide_number"])
            guides = sorted(df.guide_number.unique())
            assert len(guides) == 3, gene
            self.genes.append(gene)
            self.stratum_idx.append(np.array([index[s] for s in strata]))
            self.cells.append(np.array([[block.loc[(s, k), "cells"] for k in guides] for s in strata], float))
            self.depth.append(np.array([[block.loc[(s, k), "median_log2_umi"] - nt_depth[s] for k in guides]
                                        for s in strata], float))
        self.S_g = np.array([len(i) for i in self.stratum_idx])


def generate(layout, signal, rng, sigma_chol, depth_slope=DEPTH_SLOPE_PER_LOG2, anchor=True):
    """One panel of observed guide-to-control vectors.

    signal: list of arrays (S_g, 3, P), the planted noiseless guide-to-control responses.
    sigma_chol: (P, P) Cholesky factor of the per-CELL programme covariance in SD units.
    Returns a list of arrays (S_g, 3, P).
    """
    P = sigma_chol.shape[0]
    anchors = (rng.normal(size=(len(layout.strata), P)) @ sigma_chol.T) / np.sqrt(layout.n_nt)[:, None] \
        if anchor else np.zeros((len(layout.strata), P))
    out = []
    for g, X in enumerate(signal):
        S = X.shape[0]
        noise = (rng.normal(size=(S, 3, P)) @ sigma_chol.T) / np.sqrt(layout.cells[g])[..., None]
        # L7: thinning (fewer UMIs) LOWERS every programme by 0.743 SD per halving, so a guide shallower than its
        # NT pool (depth offset < 0) shifts DOWN. Corrected 2026-10-27 (consultation 208): this line first read
        # -depth_slope * depth, which gave a guide at half NT depth +0.743; rounds 9b-11 carry that sign.
        depth = depth_slope * layout.depth[g][..., None] * np.ones(P)
        out.append(X + noise + depth - anchors[layout.stratum_idx[g]][:, None, :])
    return out


def mean_noise_variance(layout, sigma2_cell=1.0):
    """Per gene, the (S_g, 3) variance of a guide-mean coordinate excluding the shared anchor - what the
    statistic's noise normalisation should use instead of a single sigma^2."""
    return [sigma2_cell / c for c in layout.cells]
