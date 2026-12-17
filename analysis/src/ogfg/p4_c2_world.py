"""C2's admission world with the REAL preprocessing (consultation 208, point 5), from Gaussian cells.

`p4_c2_generator` plants guide-to-control vectors directly in whitened units, with the whitening exact and the depth
shift known. Consultation 208 required the decisive scenarios to run through the operations the series actually
performs (`scripts/ms/classw_prepare.py`, `src/ogfg/mx_capture.scores`, `src/ogfg/depth_adjust.residualise`), per
stratum:

1. **calibration NT cells**: in the depth-adjusted variant, one least-squares slope per programme of z on log2 UMI
   centred at the calibration mean (`residualise`), fitted on these cells only; then the OAS-shrunk covariance of the
   (residualised) z of these cells (`oas_covariance`) - the stratum's `cov_nt`;
2. **construction NT cells**: the control mean of (residualised) z;
3. **guide cells**: per guide, the mean of (residualised) z;
4. guide mean minus control mean, in a **declared metric** built from the `cov_nt` alone (`vectors`).

The calibration NT cells are drawn individually, since they are what the estimators read. Guide and construction cells
enter only through their means and mean log2 UMI, which is exact for Gaussian cells: the mean of residualised z over a
group is mean(z) - (mean log2 UMI - centre) * slope. The cells' NT intercept cancels in the contrast and is set to 0.

Cell model, per stratum s, in the series' programme-z units (z is standardised on calibration NT, so a calibration
cell's z has unit variance including depth): log2 UMI ~ N(m_s + offset, sd_s^2), with `offset` the guide's layout
depth offset (0 for NT); z = signal + beta_s (log2 UMI - m_s) + e, e ~ N(0, Sigma_s). `Sigma_s`, `beta_s` and `sd_s`
are parameters: until the NT-only reads are specified and frozen (consultation 208, point 8) they come from
`synthetic_strata`, a stated parametric family, and are replaced by NT estimates afterwards.

`vectors` is the one function that turns per-unit summaries into the statistic's input; the real analysis is to call
the same function on the Class-W NPZ summaries, so the world and the data share it.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ogfg.ms_recurrence import oas_covariance, whitener
from ogfg.p4_c2_generator import ROOT, STRATA_NT

METRICS = ("panel", "stratum", "none")


def with_calibration(layout, root=ROOT):
    """Attach the calibration-NT pool size per stratum (`n_cal`, aligned with `layout.strata`) from the Class-W
    preparation's `strata_nt.csv` - a design key, like the construction pool size `n_nt` the layout already holds."""
    nt = pd.read_csv(root / STRATA_NT, usecols=["line", "pathway", "calibration"])
    nt["stratum"] = nt.line + "_" + nt.pathway
    layout.n_cal = nt.set_index("stratum").loc[layout.strata, "calibration"].to_numpy(float)
    return layout


@dataclass
class Strata:
    """Per-stratum truth: Sigma (S, P, P) residual cell covariance of z, beta (S, P) depth slope per log2 UMI,
    sd (S,) the SD of a cell's log2 UMI, and `df`, the degrees of freedom of the calibration cells' residual (inf:
    Gaussian; finite: multivariate t with the same covariance - one chi-square scale per cell, as a library-wide cell
    effect would act). Consultation 209 asked for non-Gaussian cells; the calibration cells are drawn individually, and
    the guide and construction MEANS are drawn exactly as means of n such cells: conditional on
    the cells' chi-square scales q_c the mean is Gaussian with covariance (df - 2) Sigma sum_c 1/q_c / n^2."""
    Sigma: np.ndarray
    beta: np.ndarray
    sd: np.ndarray
    df: float = np.inf

    def __post_init__(self):
        self.chol = np.linalg.cholesky(self.Sigma)


def mean_scale(rng, n, df):
    """Per count n, the factor f = sqrt((df - 2) sum_c 1/q_c / n), q_c ~ chi2(df), by which the mean of n multivariate-t
    cells scales an N(0, Sigma / n) draw; E[f^2] = 1. Ones (and no random draw) when df is inf."""
    n = np.atleast_1d(np.asarray(n, dtype=float))
    if not np.isfinite(df):
        return np.ones(n.shape)
    out = np.empty(n.shape)
    for i, m in enumerate(n.astype(int)):
        out[i] = np.sqrt((df - 2) * (1.0 / rng.chisquare(df, size=m)).sum() / m)
    return out


def cell_residuals(rng, n, chol, df):
    """n cells' residual z with covariance chol chol^T: Gaussian, or multivariate t with `df` > 2 degrees of freedom."""
    e = rng.normal(size=(n, chol.shape[0])) @ chol.T
    if np.isfinite(df):
        e = e * np.sqrt((df - 2) / rng.chisquare(df, size=n))[:, None]
    return e


def synthetic_strata(n_strata, P, rng, beta=0.743, sd=0.6, rho=(0.1, 0.4), common_rank=3, common_scale=0.35,
                     own_rank=2, own_scale=0.25, beta_cv=0.0):
    """A stated parametric family for the per-stratum truth, used until NT estimates replace it.

    Correlation among programmes = an equicorrelation rho_s (drawn per stratum in `rho`) plus a common low-rank part
    (the same programme overlap in every stratum) plus a stratum-specific low-rank part, rescaled so that a calibration
    cell's z has unit variance once the depth term beta_s^2 sd^2 is added. beta_s = beta (1 + beta_cv * N(0, 1)) per
    programme and stratum; beta = 0.743 is L7's per-log2 law."""
    L0 = rng.normal(scale=common_scale, size=(P, common_rank))
    Sig, B = np.empty((n_strata, P, P)), np.empty((n_strata, P))
    for s in range(n_strata):
        r = rng.uniform(*rho)
        Ls = rng.normal(scale=own_scale, size=(P, own_rank))
        C = (1 - r) * np.eye(P) + r * np.ones((P, P)) + L0 @ L0.T + Ls @ Ls.T
        d = np.sqrt(np.diag(C))
        C = C / np.outer(d, d)
        B[s] = beta * (1 + beta_cv * rng.normal(size=P))
        resid = np.clip(1 - B[s] ** 2 * sd ** 2, 0.05, None)
        Sig[s] = C * np.sqrt(np.outer(resid, resid))
    return Strata(Sig, B, np.full(n_strata, float(sd)))


def to_raw(signal, truth):
    """Signal planted in the panel's TRUE whitened coordinates (where the a-priori benchmark is defined: noise of a
    guide-mean coordinate 1/n), carried back to programme-z units: X Sigma_bar^(1/2), Sigma_bar the strata-averaged
    residual covariance. The panel metric then returns it up to the covariance's estimation error."""
    vals, vecs = np.linalg.eigh(truth.Sigma.mean(axis=0))
    root = (vecs * np.sqrt(vals)) @ vecs.T
    return [X @ root for X in signal]


def stratum_summaries(layout, truth, signal, rng):
    """Both representations of one panel from the same cells, exactly as `classw_prepare` stores them: per variant
    (True = depth-adjusted, False = primary) a tuple (units, cov, slopes) with units[g] a list over the gene's strata of
    dict(sums, counts, c, stratum), cov (S, P, P) the cov_nt and slopes (S, P) the fitted slopes (zeros for the
    primary, which subtracts nothing)."""
    n_strata, P = truth.beta.shape
    cov = {True: np.empty((n_strata, P, P)), False: np.empty((n_strata, P, P))}
    slopes, centre, con = np.zeros((n_strata, P)), np.zeros(n_strata), {True: [], False: []}
    for s in range(n_strata):
        n_cal = int(layout.n_cal[s])
        u = rng.normal(scale=truth.sd[s], size=n_cal)                        # log2 UMI - m_s
        z = cell_residuals(rng, n_cal, truth.chol[s], truth.df) + np.outer(u, truth.beta[s])
        centre[s] = u.mean()
        design = np.c_[np.ones(n_cal), u - centre[s]]
        slopes[s] = np.linalg.lstsq(design, z, rcond=None)[0][1]
        cov[False][s] = oas_covariance(z)
        cov[True][s] = oas_covariance(z - np.outer(u - centre[s], slopes[s]))
        n_con = float(layout.n_nt[s])
        u_con = rng.normal(scale=truth.sd[s] / np.sqrt(n_con))
        c = rng.normal(size=P) @ truth.chol[s].T / np.sqrt(n_con) * mean_scale(rng, n_con, truth.df)[0] \
            + u_con * truth.beta[s]
        con[False].append(c)
        con[True].append(c - (u_con - centre[s]) * slopes[s])
    units = {True: [], False: []}
    for g, X in enumerate(signal):
        rows = {True: [], False: []}
        for j, s in enumerate(layout.stratum_idx[g]):
            n = layout.cells[g][j]
            u = layout.depth[g][j] + rng.normal(size=3) * truth.sd[s] / np.sqrt(n)    # mean log2 UMI - m_s
            noise = (rng.normal(size=(3, P)) @ truth.chol[s].T) / np.sqrt(n)[:, None]
            if np.isfinite(truth.df):
                noise = noise * mean_scale(rng, n, truth.df)[:, None]
            raw = X[j] + noise + u[:, None] * truth.beta[s]
            for adj, mean in ((False, raw), (True, raw - (u - centre[s])[:, None] * slopes[s])):
                rows[adj].append(dict(sums=mean * n[:, None], counts=n, c=con[adj][s], stratum=int(s)))
        for adj in (True, False):
            units[adj].append(rows[adj])
    return {True: (units[True], cov[True], slopes), False: (units[False], cov[False], np.zeros_like(slopes))}


def metric_whiteners(cov, metric):
    """(S, P, P) programme-side transforms: one whitener for the panel from the stratum-averaged cov_nt ('panel'),
    one per stratum ('stratum'), or the identity ('none')."""
    S, P = cov.shape[0], cov.shape[1]
    if metric == "panel":
        return np.broadcast_to(whitener(cov.mean(axis=0)), (S, P, P))
    if metric == "stratum":
        return np.stack([whitener(c) for c in cov])
    if metric == "none":
        return np.broadcast_to(np.eye(P), (S, P, P))
    raise ValueError(f"metric must be one of {METRICS}")


def vectors(units, cov, metric):
    """The statistic's input from per-unit summaries: per gene an (S_g, 3, P) array of guide mean minus control mean in
    the declared metric, and per gene the mean noise variance of one coordinate of a guide mean in that metric,
    sum_i tr(W cov W) / (P n_i) averaged over its strata and guides (NT-only quantities)."""
    W = metric_whiteners(cov, metric)
    P = cov.shape[1]
    scale = np.einsum("spq,sqr,srp->s", W, cov, W) / P            # tr(W cov W) / P per stratum (W symmetric)
    X, sig2 = [], np.empty(len(units))
    for g, rows in enumerate(units):
        X.append(np.stack([(r["sums"] / r["counts"][:, None] - r["c"]) @ W[r["stratum"]] for r in rows]))
        sig2[g] = np.mean([scale[r["stratum"]] / r["counts"] for r in rows])
    return X, sig2


def generate_both(layout, truth, signal, rng, metric="panel"):
    """One panel through the real preprocessing, both variants from the same cells: {adjusted: (X, sigma2, info)}
    with X a list of (S_g, 3, P), sigma2 per gene, info dict(cov, slopes)."""
    out = {}
    for adj, (units, cov, slopes) in stratum_summaries(layout, truth, signal, rng).items():
        X, sig2 = vectors(units, cov, metric)
        out[adj] = (X, sig2, dict(cov=cov, slopes=slopes))
    return out


def generate(layout, truth, signal, rng, adjust=True, metric="panel"):
    """One variant of `generate_both`: (X, sigma2, info)."""
    return generate_both(layout, truth, signal, rng, metric)[adjust]


def nt_truth(run, layout, root=ROOT):
    """Decision 206's NT estimates as the world's truth, aligned with `layout.strata`, and a copy of the layout whose
    `depth` holds each guide's MEAN log2 UMI offset from its stratum's calibration mean (the shift the residualisation
    applies) instead of the median offset from all controls. Returns (Strata, layout copy)."""
    from copy import copy
    run = Path(root) / run
    d = np.load(run / "nt_inputs.npz", allow_pickle=False)
    if list(d["strata"]) != list(layout.strata):
        raise ValueError("NT inputs and layout disagree on the strata")
    names = d["s0_names"]
    for k in range(len(layout.strata)):
        if not np.array_equal(d[f"s{k}_names"], names):
            raise ValueError(f"stratum {layout.strata[k]} retains different programmes")
    tab = pd.read_csv(run / "strata.csv").set_index("stratum").loc[layout.strata]
    truth = Strata(np.stack([d[f"s{k}_Sigma"] for k in range(len(layout.strata))]),
                   np.stack([d[f"s{k}_beta"] for k in range(len(layout.strata))]),
                   tab.cal_log2_umi_sd.to_numpy(float))
    g = pd.read_csv(run / "guide_depth.csv").sort_values(["target", "stratum", "guide_number"])
    by = {key: df.mean_log2_umi_offset.to_numpy(float) for key, df in g.groupby(["target", "stratum"], sort=False)}
    out = copy(layout)
    out.depth = [np.stack([by[(gene, layout.strata[s])] for s in idx]) for gene, idx in zip(layout.genes, layout.stratum_idx)]
    if any(d.shape != c.shape for d, c in zip(out.depth, layout.cells)):
        raise ValueError("guide depth table does not cover the layout")
    return truth, out
