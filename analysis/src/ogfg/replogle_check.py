"""Compare a guide's response with the perturbation profiles of an external screen (notebook 01.9, decision 035).

The external screen is the K562 genome-scale CRISPRi Perturb-seq of Replogle et al. 2022, in its pseudobulk form: one
row of z-scores per perturbation. Everything here is a plain function of arrays, so it can be tested on synthetic data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

CLIP = 5.0          # |z| is clipped here; the finite 99.9th percentile of |z| in the file is 0.79 (decision 035, addendum)


def load_bulk(path) -> dict:
    """The pseudobulk matrix with non-finite z set to missing and |z| clipped, plus per-perturbation metadata.

    Row names look like `1234_GENE_P1P2_ENSG...` (promoter variant P1, P2 or P1P2) or `1234_non-targeting_...`."""
    import anndata

    adata = anndata.read_h5ad(path)
    z = np.asarray(adata.X, dtype=np.float32)
    finite = np.isfinite(z)
    nonfinite = int((~finite).sum())
    z = np.where(finite, np.clip(z, -CLIP, CLIP), np.nan).astype(np.float32)
    names = pd.Series(adata.obs.index.astype(str))
    parts = names.str.split("_", n=3, expand=True)
    obs = adata.obs.copy()
    obs["gene"] = parts[1].to_numpy()
    obs["variant"] = parts[2].to_numpy()
    obs["non_targeting"] = names.str.contains("non-targeting").to_numpy()
    return {"z": z, "obs": obs, "genes": adata.var["gene_name"].astype(str).to_numpy(), "nonfinite": nonfinite}


def one_row_per_gene(obs: pd.DataFrame) -> pd.DataFrame:
    """Targeted perturbations only, one row per gene: the one with the lowest remaining target expression (`fold_expr`),
    the one with more cells on a tie. Returns the chosen rows with their integer position in `obs`."""
    table = obs.assign(position=np.arange(len(obs)))
    table = table.loc[~table.non_targeting]
    table = table.sort_values(["gene", "fold_expr", "num_cells_filtered"], ascending=[True, True, False])
    return table.drop_duplicates("gene", keep="first").sort_values("position")


def column_index(genes: np.ndarray, wanted) -> tuple[np.ndarray, list]:
    """Positions of `wanted` symbols among the columns (first occurrence of a symbol), and the symbols found."""
    first = {}
    for position, name in enumerate(genes):
        first.setdefault(name, position)
    found = [g for g in wanted if g in first]
    return np.array([first[g] for g in found], dtype=int), found


def agreement(z: np.ndarray, rows: np.ndarray, cols: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """A(k) = mean over genes g of s_g * z[k, g] for every row k; missing z ignored; NaN when nothing is left."""
    block = z[np.ix_(rows, cols)] * signs[None, :]
    count = np.isfinite(block).sum(axis=1)
    total = np.nansum(block, axis=1)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def upper_tail(value: float, null: np.ndarray) -> float:
    """One-sided empirical p: (1 + number of null values >= value) / (1 + number of null values)."""
    null = null[np.isfinite(null)]
    return float((1 + (null >= value).sum()) / (1 + len(null)))


def percentile(value: float, null: np.ndarray) -> float:
    """Share of the null (in per cent) strictly below the value."""
    null = null[np.isfinite(null)]
    return float(100.0 * (null < value).mean())


def joint_null(values: np.ndarray, size: int, draws: int, rng) -> np.ndarray:
    """Mean of `size` randomly chosen entries of `values`, `draws` times.

    The agreement of the mean z-vector of a set of perturbations equals the mean of their individual agreements (up to
    missing entries), so the joint statistic needs no second matrix product."""
    values = values[np.isfinite(values)]
    return np.array([values[rng.choice(len(values), size, replace=False)].mean() for _ in range(draws)])


def profile_spearman(z: np.ndarray, rows: np.ndarray, cols: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Spearman correlation of `y` (one value per column in `cols`) with every row of z; missing entries dropped per row."""
    block = z[np.ix_(rows, cols)].astype(np.float64)
    bad = np.isnan(block).any(axis=1)
    out = np.full(len(rows), np.nan)
    ok = ~bad
    if ok.any():
        ranks = stats.rankdata(block[ok], axis=1)
        ranks = ranks - ranks.mean(axis=1, keepdims=True)
        ry = stats.rankdata(y)
        ry = ry - ry.mean()
        denominator = np.sqrt((ranks ** 2).sum(axis=1) * (ry ** 2).sum())
        with np.errstate(invalid="ignore", divide="ignore"):
            out[ok] = (ranks @ ry) / denominator
    for i in np.flatnonzero(bad):
        keep = ~np.isnan(block[i])
        if keep.sum() > 2:
            out[i] = stats.spearmanr(block[i, keep], y[keep])[0]
    return out


def phenotype_strength(z: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """sqrt(mean over genes of z^2) * sqrt(cells): near 1 for a perturbation that does nothing, whatever its cell count."""
    with np.errstate(invalid="ignore"):
        return np.sqrt(np.nanmean(z.astype(np.float64) ** 2, axis=1)) * np.sqrt(np.asarray(cells, dtype=np.float64))


def partial_spearman(x: np.ndarray, y: np.ndarray, covariate: np.ndarray) -> float:
    """Spearman correlation of x and y with the (rank of the) covariate removed from both."""
    rx, ry, rc = (stats.rankdata(v) for v in (x, y, covariate))
    rc = rc - rc.mean()
    denominator = (rc ** 2).sum()

    def residual(r):
        r = r - r.mean()
        return r - rc * ((r @ rc) / denominator) if denominator > 0 else r

    a, b = residual(rx), residual(ry)
    scale = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a @ b) / scale) if scale > 0 else float("nan")


def bootstrap_difference(first: tuple, second: tuple, draws: int, rng) -> np.ndarray:
    """Distribution of partial_spearman(first) - partial_spearman(second), resampling the cells of each group.

    `first` and `second` are (x, y, covariate) arrays of one group each."""
    out = np.empty(draws)
    n1, n2 = len(first[0]), len(second[0])
    for d in range(draws):
        i = rng.integers(0, n1, n1)
        j = rng.integers(0, n2, n2)
        out[d] = partial_spearman(*(a[i] for a in first)) - partial_spearman(*(a[j] for a in second))
    return out
