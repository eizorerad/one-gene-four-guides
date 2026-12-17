"""Guide position, K562 TSS signal, chromatin and target knockdown — the calculations of notebook 01.6.

Coordinates are hg38, 1-based and inclusive unless a function says otherwise. "Downstream" follows the target gene:
higher coordinates for a + gene, lower for a - gene. An offset is the distance from a TSS to the base on the
downstream side of the Cas9 break, the CRISPick convention (`sgRNA 'Cut' Position` is the base right of the break).
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DESIGN_WINDOW = (-50, 300)      # "Target Domain" of the design file, relative to the TSS
PREFERRED_ZONE = (25, 75)       # first picking round of the designer ("Picking Notes"), relative to the design TSS
TSS_HALF_WIDTH = 1000           # bases either side of the design TSS searched for K562 TSS signal
RESOLVED_TSS_MIN_SIGNAL = 20.0  # pooled signal within TSS_HALF_WIDTH below which the K562 TSS is "not resolved"
HISTONE_HALF_WIDTH = 100        # histone marks are averaged over cut - 100 .. cut + 100 (201 bases)
PERMUTATIONS = [np.array(p) for p in itertools.permutations(range(4))]


# ---------------------------------------------------------------------------------------------- coordinates
def downstream_base(cut_position: int, gene_strand: str) -> int:
    """Base on the downstream side of the break (CRISPick cut position = first base right of the break)."""
    return cut_position if gene_strand == "+" else cut_position - 1


def offset_from_tss(cut_position, gene_strand: str, tss):
    """Distance of the break from a TSS in gene orientation (positive = downstream); works on arrays of TSS."""
    base = downstream_base(cut_position, gene_strand)
    return np.asarray(base - np.asarray(tss)) if gene_strand == "+" else np.asarray(np.asarray(tss) - base)


def distance_from_zone(offset, zone: tuple[int, int] = PREFERRED_ZONE):
    """0 inside the zone, otherwise the number of bases to its nearest edge."""
    offset = np.asarray(offset)
    return np.maximum(np.maximum(zone[0] - offset, offset - zone[1]), 0)


def footprint(spacer_start: int, spacer_end: int, pam_start: int, pam_end: int) -> tuple[int, int]:
    """Protospacer + PAM (23 nt) as one 1-based inclusive interval."""
    return min(spacer_start, pam_start), max(spacer_end, pam_end)


def histone_window(cut_position: int, half_width: int = HISTONE_HALF_WIDTH) -> tuple[int, int]:
    return cut_position - half_width, cut_position + half_width


# ---------------------------------------------------------------------------------------------- signal
def window_mean(track, chrom: str, start: int, end: int) -> tuple[float, float]:
    """Mean of a bigWig over a 1-based inclusive window (bases without an item ignored) and the covered share."""
    values = track.values(chrom, start - 1, end)
    covered = np.isfinite(values)
    return (float(values[covered].mean()) if covered.any() else float("nan")), float(covered.mean())


def tss_signal(tracks, chrom: str, centre: int, half_width: int = TSS_HALF_WIDTH) -> pd.DataFrame:
    """Pooled |signal| of strand-matched 5'-end tracks per base around `centre` (rows: 1-based positions)."""
    positions = np.arange(centre - half_width, centre + half_width + 1)
    total = np.zeros(len(positions))
    for track in tracks:
        total += np.abs(np.nan_to_num(track.values(chrom, positions[0] - 1, positions[-1])))
    return pd.DataFrame({"position": positions, "signal": total})


def resolve_tss(profile: pd.DataFrame, gene_strand: str, design_tss: int,
                min_signal: float = RESOLVED_TSS_MIN_SIGNAL) -> dict:
    """Dominant position and total of a TSS profile; `resolved` when the total reaches `min_signal`."""
    total = float(profile.signal.sum())
    top = int(profile.signal.to_numpy().argmax())
    position = int(profile.position.iloc[top])
    shift = position - design_tss if gene_strand == "+" else design_tss - position
    return {"signal_total": total, "peak_position": position, "peak_signal": float(profile.signal.iloc[top]),
            "peak_offset": int(shift), "resolved": total >= min_signal}


def design_window_coverage(profile: pd.DataFrame, cut_position: int, gene_strand: str,
                           window: tuple[int, int] = DESIGN_WINDOW) -> float:
    """Share of the TSS signal at positions t for which this break lies inside [t + window[0], t + window[1]]."""
    total = profile.signal.sum()
    if total <= 0:
        return float("nan")
    offsets = offset_from_tss(cut_position, gene_strand, profile.position.to_numpy())
    inside = (offsets >= window[0]) & (offsets <= window[1])
    return float(profile.signal.to_numpy()[inside].sum() / total)


def ccre_overlap_bp(entries: pd.DataFrame, start: int, end: int, cls: str = "Promoter") -> int:
    """Bases of the 1-based inclusive interval inside cCREs of one class (bigBed starts are 0-based)."""
    if entries.empty:
        return 0
    hit = entries[entries.cCRE_class == cls]
    return int(sum(max(0, min(e, end) - max(s + 1, start) + 1) for s, e in zip(hit.chromStart, hit.chromEnd)))


def ccre_class_at(entries: pd.DataFrame, position: int) -> str:
    """Class of the cCRE that contains a base (the first if several), or "none"."""
    hit = entries[(entries.chromStart < position) & (entries.chromEnd >= position)]
    return str(hit.cCRE_class.iloc[0]) if len(hit) else "none"


# ---------------------------------------------------------------------------------------------- knockdown
def gene_counts_per_cell(interim: Path, gene_indices, n_genes: int, chunk: int = 50_000_000) -> np.ndarray:
    """Counts of chosen genes for every cell, read from the binary CSC export without loading the matrix.

    The export holds a genes x cells CSC matrix: `i` = gene index of every non-zero entry, `p` = cell boundaries."""
    indices = np.memmap(Path(interim) / "counts_csc_i.int32.bin", dtype="<i4", mode="r")
    values = np.memmap(Path(interim) / "counts_csc_x.int32.bin", dtype="<i4", mode="r")
    indptr = np.fromfile(Path(interim) / "counts_csc_p.float64.bin", dtype="<f8").astype(np.int64)
    slot = np.full(n_genes, -1, dtype=np.int32)
    slot[np.asarray(gene_indices)] = np.arange(len(gene_indices))
    out = np.zeros((len(indptr) - 1, len(gene_indices)), dtype=np.int64)
    for a in range(0, len(indices), chunk):
        b = min(a + chunk, len(indices))
        s = slot[np.asarray(indices[a:b])]
        hit = np.flatnonzero(s >= 0)
        position = a + hit
        cell = np.searchsorted(indptr, position, side="right") - 1
        out[cell, s[hit]] = np.asarray(values[position])
    return out


def knockdown_bootstrap(guide: np.ndarray, control: np.ndarray, n_boot: int, rng, floor: float = -8.0) -> dict:
    """log2(mean guide / mean control) with a cell bootstrap; a resample without any molecule counts as `floor`.

    `se_guide` resamples only the guide's cells (the control cancels in differences between guides of one gene);
    the interval also resamples the control cells."""
    baseline = control.mean()
    guide_means = guide[rng.integers(0, len(guide), size=(n_boot, len(guide)))].mean(axis=1)
    control_means = control[rng.integers(0, len(control), size=(n_boot, len(control)))].mean(axis=1)
    with np.errstate(divide="ignore"):
        log_guide = np.maximum(np.log2(guide_means / baseline), floor)
        log_total = np.maximum(np.log2(guide_means / control_means), floor)
    estimate = float(np.log2(guide.mean() / baseline)) if guide.mean() > 0 else floor
    return {"log2": estimate, "ci_low": float(np.percentile(log_total, 2.5)),
            "ci_high": float(np.percentile(log_total, 97.5)), "se_guide": float(log_guide.std(ddof=1))}


# ---------------------------------------------------------------------------------------------- statistics
def cochran_q(y: np.ndarray, se: np.ndarray) -> tuple[float, float]:
    """Cochran's Q and its chi-square p-value (k - 1 degrees of freedom) for k estimates with standard errors."""
    weight = 1.0 / np.maximum(np.asarray(se, dtype=float), 1e-6) ** 2
    centre = (weight * y).sum() / weight.sum()
    q = float((weight * (y - centre) ** 2).sum())
    return q, float(stats.chi2.sf(q, len(y) - 1))


def leave_one_out_outlier(y: np.ndarray, se: np.ndarray) -> tuple[int, float]:
    """Index of the guide that differs most from the inverse-variance mean of the others, and its z."""
    y, se = np.asarray(y, dtype=float), np.maximum(np.asarray(se, dtype=float), 1e-6)
    weight = 1.0 / se ** 2
    z = np.empty(len(y))
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        centre = (weight[keep] * y[keep]).sum() / weight[keep].sum()
        z[i] = (y[i] - centre) / np.sqrt(se[i] ** 2 + 1.0 / weight[keep].sum())
    i = int(np.abs(z).argmax())
    return i, float(z[i])


def within_gene_rho_table(features: list[np.ndarray], outcomes: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Spearman rho between a feature and the outcome under every permutation of the four outcomes, per gene.

    Returns (table of shape genes x 24, mask of genes where the feature is not constant). Row entry k uses the
    outcomes reordered by PERMUTATIONS[k]; k = 0 is the observed pairing."""
    table = np.zeros((len(features), len(PERMUTATIONS)))
    usable = np.zeros(len(features), dtype=bool)
    for g, (x, y) in enumerate(zip(features, outcomes)):
        rx, ry = stats.rankdata(x), stats.rankdata(y)
        if np.ptp(rx) == 0:
            continue
        usable[g] = True
        for k, perm in enumerate(PERMUTATIONS):
            table[g, k] = np.corrcoef(rx, ry[perm])[0, 1]
    return table, usable


def within_gene_permutation_test(table: np.ndarray, usable: np.ndarray, n_draws: int, seed) -> dict:
    """Mean within-gene rho against labels shuffled within genes (Monte Carlo over the 24^genes pairings)."""
    rho = table[usable]
    observed = float(rho[:, 0].mean())
    null = null_distribution(table, usable, n_draws, seed)
    p = (1 + int((np.abs(null) >= abs(observed) - 1e-12).sum())) / (1 + n_draws)
    return {"mean_rho": observed, "p": p, "genes": int(usable.sum()),
            "same_sign": int((np.sign(rho[:, 0]) == np.sign(observed)).sum()), "null_sd": float(null.std(ddof=1)),
            "null_abs_q95": float(np.quantile(np.abs(null), 0.95))}


def holm(p: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)[::-1]
    adjusted = np.empty(len(p))
    running = 1.0
    for rank, i in enumerate(order):
        running = min(running, p[i] * len(p) / (len(p) - rank))
        adjusted[i] = running
    return adjusted


def centre_within_genes(values: np.ndarray, gene_ids: np.ndarray) -> np.ndarray:
    """Subtract each gene's mean from its rows (columns handled separately)."""
    values = np.asarray(values, dtype=float)
    out = values.copy()
    for gene in np.unique(gene_ids):
        rows = gene_ids == gene
        out[rows] -= values[rows].mean(axis=0)
    return out


def logo_ridge_r2(features: np.ndarray, outcome: np.ndarray, gene_ids: np.ndarray, penalty: float = 1.0) -> float:
    """Out-of-sample R2 of a leave-one-gene-out ridge on within-gene-centred features and outcome.

    Features are centred within genes and scaled by their global SD; the model has no intercept, so it predicts
    each guide's deviation from its own gene's mean. 1 - SSE / SST with SST = sum of the squared deviations."""
    x = centre_within_genes(features, gene_ids)
    scale = x.std(axis=0, ddof=1)
    x = x / np.where(scale > 0, scale, 1.0)
    y = centre_within_genes(np.asarray(outcome, dtype=float)[:, None], gene_ids)[:, 0]
    sse = 0.0
    for gene in np.unique(gene_ids):
        test = gene_ids == gene
        train = ~test
        beta = np.linalg.solve(x[train].T @ x[train] + penalty * np.eye(x.shape[1]), x[train].T @ y[train])
        sse += float(((y[test] - x[test] @ beta) ** 2).sum())
    return 1.0 - sse / float((y ** 2).sum())


def logo_permutation_test(features: np.ndarray, outcome: np.ndarray, gene_ids: np.ndarray, n_draws: int, seed,
                          penalty: float = 1.0) -> dict:
    """R2 of the leave-one-gene-out ridge against outcomes shuffled within genes."""
    observed = logo_ridge_r2(features, outcome, gene_ids, penalty)
    rng = np.random.default_rng(seed)
    outcome = np.asarray(outcome, dtype=float)
    rows = {gene: np.flatnonzero(gene_ids == gene) for gene in np.unique(gene_ids)}
    null = np.empty(n_draws)
    for d in range(n_draws):
        shuffled = outcome.copy()
        for index in rows.values():
            shuffled[index] = outcome[rng.permutation(index)]
        null[d] = logo_ridge_r2(features, shuffled, gene_ids, penalty)
    p = (1 + int((null >= observed - 1e-12).sum())) / (1 + n_draws)
    return {"r2": observed, "p": p, "null_median": float(np.median(null)), "null_q95": float(np.percentile(null, 95))}


# ---------------------------------------------------------------------------------------------- amendment 1 (decision 014)
def tss_status(signal_total: float, rampage_offset: int, cage_offset: int, min_signal: float = RESOLVED_TSS_MIN_SIGNAL,
               agree_bp: int = 50) -> str:
    """"resolved" (strong pooled signal and both assays put the peak within `agree_bp`), "ambiguous" (strong, assays differ)
    or "weak" (pooled signal below the threshold: the peak position is not meaningful)."""
    if signal_total < min_signal:
        return "weak"
    return "resolved" if abs(rampage_offset - cage_offset) <= agree_bp else "ambiguous"


def pairs_separated(y, se, k: float = 2.0) -> int:
    """Number of the pairwise differences of the estimates that exceed k combined standard errors."""
    y, se = np.asarray(y, dtype=float), np.asarray(se, dtype=float)
    return int(sum(abs(y[i] - y[j]) > k * np.hypot(se[i], se[j]) for i, j in itertools.combinations(range(len(y)), 2)))


def matched_pairs(table: pd.DataFrame, max_cut_distance: int = 3, same_strand_only: bool = True) -> pd.DataFrame:
    """Same-gene guide pairs whose breaks lie at most `max_cut_distance` bp apart (same site), by default on the same strand.

    Needs columns gene, guide, strand, offset, depth, se_guide, on_target, gc. `d_depth` = depth(a) - depth(b) with a the guide
    with the higher on-target score, so that a positive `d_depth` means the higher-scoring guide repressed deeper."""
    rows = []
    for gene, sub in table.groupby("gene"):
        for (_, a), (_, b) in itertools.combinations(list(sub.iterrows()), 2):
            if (same_strand_only and a.strand != b.strand) or abs(a.offset - b.offset) > max_cut_distance:
                continue
            if a.on_target < b.on_target:
                a, b = b, a
            se = float(np.hypot(a.se_guide, b.se_guide))
            rows.append({"gene": gene, "guide_a": a.guide, "guide_b": b.guide, "same_strand": bool(a.strand == b.strand),
                         "cut_distance": int(abs(a.offset - b.offset)),
                         "d_depth": float(a.depth - b.depth), "se_diff": se, "z": float((a.depth - b.depth) / se),
                         "d_on_target": float(a.on_target - b.on_target), "d_gc": float(a.gc - b.gc),
                         "var_true": float(((a.depth - b.depth) ** 2 - a.se_guide ** 2 - b.se_guide ** 2) / 2)})
    return pd.DataFrame(rows)


def _noise_corrected_gene_variance(table: pd.DataFrame, genes) -> pd.Series:
    """Per gene: sample variance of the four depths minus the mean squared guide-only SE."""
    sub = table[table.gene.isin(genes)]
    return sub.groupby("gene").apply(lambda s: s.depth.var(ddof=1) - (s.se_guide ** 2).mean(), include_groups=False)


def same_site_variance_share(pairs: pd.DataFrame, table: pd.DataFrame) -> dict:
    """Share of the within-gene variance of depth that is present between guides at the same site (noise-corrected).

    Numerator: mean over pairs of (d^2 - se_a^2 - se_b^2) / 2. Denominator: mean over the genes that have a pair of the
    sample variance of the four guides minus their mean squared SE."""
    genes = pairs.gene.unique()
    sub = table[table.gene.isin(genes)]
    per_gene = _noise_corrected_gene_variance(table, genes)
    numerator, denominator = float(pairs.var_true.mean()), float(per_gene.mean())
    return {"pairs": len(pairs), "genes": len(genes), "pair_variance": numerator, "gene_variance": denominator,
            "share": numerator / denominator, "median_abs_delta": float(pairs.d_depth.abs().median()),
            "pairs_above_2se": int((pairs.z.abs() > 2).sum()),
            "median_within_gene_sd": float(sub.groupby("gene").depth.std().median())}


def same_site_share_variants(pairs: pd.DataFrame, pairs_any_strand: pd.DataFrame, table: pd.DataFrame, n_boot: int, seed) -> dict:
    """How much the same-site variance share depends on the estimator (descriptive; 13 pairs come from 9 genes).

    headline: as `same_site_variance_share`; equal_genes: the numerator is also a mean over genes (each gene counts once);
    opposite_strand: pairs of either strand are included; bootstrap_low/high/negative: genes resampled with replacement
    (headline definition), the 2.5% and 97.5% quantiles and the fraction of resamples with a negative ratio."""
    genes = pairs.gene.unique()
    denominator = _noise_corrected_gene_variance(table, genes)
    per_gene_numerator = pairs.groupby("gene").var_true.mean()
    rng = np.random.default_rng(seed)
    pair_values = {gene: pairs.loc[pairs.gene == gene, "var_true"].to_numpy() for gene in genes}
    shares = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.choice(genes, size=len(genes), replace=True)
        shares[i] = np.concatenate([pair_values[g] for g in pick]).mean() / np.mean([denominator[g] for g in pick])
    return {"headline": same_site_variance_share(pairs, table)["share"],
            "equal_genes": float(per_gene_numerator.mean() / denominator.mean()),
            "opposite_strand": same_site_variance_share(pairs_any_strand, table)["share"],
            "opposite_strand_pairs": int(len(pairs_any_strand) - len(pairs)),
            "expected_pairs_above_2se": float(len(pairs) * 2 * stats.norm.sf(2.0)),
            "bootstrap_low": float(np.percentile(shares, 2.5)), "bootstrap_high": float(np.percentile(shares, 97.5)),
            "bootstrap_negative": float((shares < 0).mean())}


def pair_table(table: pd.DataFrame, k: float = 2.0) -> pd.DataFrame:
    """All pairs of guides within every gene (guide a before guide b): difference of the depths, its guide-only SE and z, whether
    it exceeds `k` SE, and whether the control-inclusive intervals kd_low..kd_high of the two guides overlap.

    The control cancels in a difference between two guides of one gene, so `separated` uses the guide-only SE; the printed
    intervals include the uncertainty of the shared control and can overlap for a separated pair. Needs gene, guide, depth,
    se_guide, kd_low, kd_high."""
    rows = []
    for gene, sub in table.groupby("gene"):
        for (_, a), (_, b) in itertools.combinations(list(sub.sort_values("guide").iterrows()), 2):
            se = float(np.hypot(a.se_guide, b.se_guide))
            d = float(a.depth - b.depth)
            rows.append({"gene": gene, "guide_a": a.guide, "guide_b": b.guide, "d_depth": d, "se_diff": se, "z": d / se,
                         "separated": abs(d) > k * se, "intervals_overlap": not (a.kd_high < b.kd_low or b.kd_high < a.kd_low)})
    return pd.DataFrame(rows)


def sign_test(delta_feature, delta_outcome) -> dict:
    """Two-sided sign test of the outcome following the feature over pairs (pairs with a zero difference are dropped)."""
    f, o = np.asarray(delta_feature, dtype=float), np.asarray(delta_outcome, dtype=float)
    keep = (f != 0) & (o != 0)
    agree = int((np.sign(f[keep]) == np.sign(o[keep])).sum())
    n = int(keep.sum())
    return {"pairs": n, "agree": agree, "p": float(stats.binomtest(agree, n, 0.5).pvalue) if n else float("nan")}


def null_distribution(table: np.ndarray, usable: np.ndarray, n_draws: int, seed) -> np.ndarray:
    """Sample of the mean within-gene rho with the outcomes shuffled within genes (depends on the features only)."""
    rho = table[usable]
    draws = np.random.default_rng(seed).integers(0, len(PERMUTATIONS), size=(n_draws, len(rho)))
    return rho[np.arange(len(rho))[None, :], draws].mean(axis=1)


def minimum_attainable_p(table: np.ndarray, usable: np.ndarray) -> float:
    """Smallest two-sided permutation p any outcome could give: P(|T*| >= the largest possible |T|), exactly.

    The largest T needs every gene at its own best pairing; each gene contributes the share of the 24 pairings that reach it."""
    rho = table[usable]
    if not len(rho):
        return float("nan")
    top = np.array([(row >= row.max() - 1e-12).sum() for row in rho]) / len(PERMUTATIONS)
    bottom = np.array([(row <= row.min() + 1e-12).sum() for row in rho]) / len(PERMUTATIONS)
    t_max, t_min = rho.max(axis=1).mean(), rho.min(axis=1).mean()
    upper, lower = float(np.prod(top)), float(np.prod(bottom))
    if abs(t_max - abs(t_min)) < 1e-12:
        return min(1.0, upper + lower)
    return upper if t_max > abs(t_min) else lower


def power_simulation(features: list[np.ndarray], se: list[np.ndarray], scale: float, r: float, thresholds, n_sim: int,
                     null_sample: np.ndarray, seed) -> dict:
    """Power of the within-gene rank statistic for a planted within-gene correlation r.

    True depth in each gene = scale * (r * z + sqrt(1 - r^2) * e) with z the standardised feature and e standard normal;
    the measured depth adds normal noise with the guide's own SE. The p-value comes from the same null sample as the real test
    (it depends on the features only)."""
    rng = np.random.default_rng(seed)
    x = np.array(features, dtype=float)                       # genes x 4
    s = np.array(se, dtype=float)
    rx = np.array([stats.rankdata(row) for row in x])
    rx_c = rx - rx.mean(axis=1, keepdims=True)
    z = (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)
    e = rng.normal(size=(n_sim,) + x.shape)
    noise = rng.normal(size=(n_sim,) + x.shape)
    y = scale * (r * z[None] + np.sqrt(1 - r ** 2) * e) + s[None] * noise
    ry = y.argsort(axis=2).argsort(axis=2).astype(float)
    ry_c = ry - ry.mean(axis=2, keepdims=True)
    rho = (rx_c[None] * ry_c).sum(axis=2) / np.sqrt((rx_c ** 2).sum(axis=1)[None] * (ry_c ** 2).sum(axis=2))
    t = rho.mean(axis=1)
    order = np.sort(np.abs(null_sample))
    p = (1 + (len(order) - np.searchsorted(order, np.abs(t) - 1e-12, side="left"))) / (1 + len(order))
    return {f"power_{q:g}": float((p <= q).mean()) for q in thresholds} | {"mean_T": float(t.mean())}


def synthetic_feature(outcomes: list[np.ndarray], r: float, seed) -> list[np.ndarray]:
    """Features with a planted within-gene correlation r to the outcomes (the pipeline positive control)."""
    rng = np.random.default_rng(seed)
    out = []
    for y in outcomes:
        z = (y - y.mean()) / y.std()
        out.append(r * z + np.sqrt(1 - r ** 2) * rng.normal(size=len(y)))
    return out


def ridge_effective_df(features: np.ndarray, gene_ids: np.ndarray, penalty: float = 1.0) -> float:
    """Effective degrees of freedom trace(X (X'X + penalty I)^-1 X') of the ridge fit on within-gene-centred, scaled features."""
    x = centre_within_genes(features, gene_ids)
    scale = x.std(axis=0, ddof=1)
    x = x / np.where(scale > 0, scale, 1.0)
    return float(np.trace(x @ np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T)))


def separation_gap(value: float, siblings: np.ndarray) -> float:
    """Gap between a guide and the nearest sibling on the outer side, in feature units (0 if inside the siblings' range)."""
    siblings = np.asarray(siblings, dtype=float)
    return float(max(value - siblings.max(), siblings.min() - value, 0.0))


def separation_ratio(value: float, siblings: np.ndarray) -> float:
    """Gap between a guide and the nearest sibling on the outer side, in units of the siblings' range (0 if inside the range)."""
    gap = separation_gap(value, siblings)
    span = float(np.ptp(np.asarray(siblings, dtype=float)))
    return float("inf") if span == 0 and gap > 0 else (0.0 if gap == 0 else gap / span)
