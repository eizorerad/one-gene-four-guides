"""Does a guide's own response follow the guide? Class-W recurrence statistics of the Mixscale series (protocol
mixscale-series-v1 §7, as revised after consultation 101).

Per stratum s and gene with three guides (labels 0, 1, 2 = guide_number), from the guide means m_g of the stratum's
programme z (target excluded), their counts n_g and the construction-NT mean c:

- private response p_g = m_g - mean of the pooled cells of the two siblings (count-weighted), which is
  N / (N - n_g) x (m_g - m), m the pooled mean; the count-weighted p_g sum to zero;
- the gene's response d = m - c and its direction u = d / ||d|| (undefined if ||d|| <= EPS): **NT-anchored**;
- the **within-gene axis** q1 = first right singular vector of the 3 x P matrix of private responses (unidentified if
  s1 <= EPS or s1 <= s2 (1 + 1e-8)): **NT-free**.

For a pair of strata (s, t), on the programmes retained in both (u renormalised, q1 recomputed there), and **in the
pair's whitened coordinates** when the units carry their strata's per-cell covariance (x -> x Sigma^-1/2, Sigma the
mean of the two strata's OAS-shrunk calibration-NT covariances): programme z are strongly correlated (depth shifts all
of them together), and in the raw coordinates a dominant noise axis takes the first within-gene direction from the
strength axis whenever the strength spread is small, so recurrent strength lands in T2c's residual (calibration run
20261023T150555Z: 0.835 rejections in anisotropic strength-only null panels).

- T1 = cos(p_gs, p_gt) — any guide-specific part, strength included;
- T2a = cosine of the centred strength triples (p_g . u) — strength along the gene's response;
- T2b = cos(rho_gs, rho_gt), rho = p minus its projection on its own stratum's u — leaving the gene's ray from NT;
- T2c = cos(sigma_gs, sigma_gt), sigma = p minus its projection on its own stratum's q1 — the three guides not on one
  line (with G = 3 the residual is a multiple of the second singular direction).

Why two residuals. T2b reads "a guide leaves the gene's response direction"; it trusts the NT anchor. A systematic
offset w between NT cells and the targeting cells' unperturbed state tilts u in every stratum alike, and recurrent
strength then reads as a recurrent T2b (consultation 101's counterexample; reproduced in the calibration run). T2c needs
no anchor and its axis error comes from cell noise only, independent across strata; but with three guides a single
guide differing along r, its siblings equal, is collinear and invisible to it (it is absorbed by q1), so T2c can only
detect such a guide on top of strength differences along another direction.

Two nulls. The **pairing null** (consultation 101, point 2): guide identities permuted independently within each
stratum. Every guide keeps its cells, its effect, its count and its covariance; only which spacer label it carries in
each stratum is shuffled, so matched-spacer agreement is compared with agreement between unmatched siblings of the
same gene. Exact enumeration has 6^(S - 1) distinct values for a gene in S strata; draws are uniform over the 6
permutations per stratum. It is valid when guide identity carries nothing across strata, even if a residual *axis*
recurs. It is not valid when a guide-level property recurs while the residual's orientation does not: with three guides
a residual lies along one direction q2, a pair's cosine is (agreement of the guides' signs along q2) x q2_s . q2_t, and
a recurrent sign pattern (from strength ranks leaking into q2, or recurrent cell counts) with a random-signed
q2_s . q2_t makes the observed statistic vary more than the pairing null, which conditions on q2_s . q2_t (calibration
run: T2c rejected in 10-14 % of strength-recurrent null panels at alpha 0.05). The **sign-flip null** randomises the
orientation instead: each stratum's set of residuals is multiplied by an independent random sign, the guides' pairing
kept; it is valid when the residual's orientation does not recur, even if guide-level properties do, and not valid when
an axis recurs with random guide identity. A recurrent guide-specific residual violates both nulls, so the decision rule
is the **intersection-union test**: reject only if both reject (p = the larger of the two), valid under the union of the
two nulls. Undefined terms are fixed before any draw: a stratum whose axis is undefined or unidentified
leaves that statistic for that gene; a pair with any undefined cosine among its 3 x 3 entries is dropped for that
statistic in the observed value and in every draw alike.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np

EPS = 1e-12
STATISTICS = ("T1", "T2a", "T2b", "T2c", "T2d", "T2e", "T2f")


def private_responses(sums: np.ndarray, counts: np.ndarray, total: np.ndarray) -> np.ndarray:
    """p_g from per-guide sums (..., 3, P), counts (3,) and the all-cell sums (..., P)."""
    n = counts.astype(np.float64)
    N = n.sum()
    return sums / n[:, None] - (total[..., None, :] - sums) / (N - n)[:, None]


def oas_covariance(cells: np.ndarray) -> np.ndarray:
    """Oracle-approximating shrinkage (Chen et al. 2010) of the sample covariance of cells (n x P) towards mu I."""
    X = np.asarray(cells, dtype=np.float64)
    n, p = X.shape
    S = np.cov(X, rowvar=False, ddof=1)
    mu = np.trace(S) / p
    tr2, trs2 = np.trace(S) ** 2, (S ** 2).sum()
    rho = min(1.0, ((1 - 2 / p) * trs2 + tr2) / ((n + 1 - 2 / p) * (trs2 - tr2 / p)))
    return (1 - rho) * S + rho * mu * np.eye(p)


def whitener(cov: np.ndarray) -> np.ndarray:
    """Symmetric inverse square root of a positive-definite covariance."""
    w, v = np.linalg.eigh((cov + cov.T) / 2)
    if w.min() <= 0:
        raise ValueError("covariance is not positive definite")
    return (v / np.sqrt(w)) @ v.T


def unit_from_sums(sums: np.ndarray, counts: np.ndarray, control_mean: np.ndarray, cov: np.ndarray | None = None,
                   n_control: int | None = None) -> dict:
    sums = np.asarray(sums, dtype=np.float64)
    counts = np.asarray(counts)
    if sums.shape[0] != 3 or len(counts) != 3 or (counts < 2).any():
        raise ValueError("a unit needs at least two cells of each of exactly three guides")
    total = sums.sum(axis=0)
    c = np.asarray(control_mean, dtype=np.float64)
    return dict(counts=counts, sums=sums, total=total, c=c, p=private_responses(sums, counts, total),
                d=total / counts.sum() - c, means=sums / counts[:, None].astype(np.float64),
                cov=None if cov is None else np.asarray(cov, dtype=np.float64), n_control=n_control)


def unit_summary(z: np.ndarray, labels: np.ndarray, control_mean: np.ndarray, cov: np.ndarray | None = None) -> dict:
    """One (gene, stratum) from its cells: z (cells x P), labels (cells,) in {0, 1, 2}, construction-NT mean, and the
    stratum's per-cell covariance of z (OAS-shrunk, from calibration NT) for whitening."""
    z = np.asarray(z, dtype=np.float64)
    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=3)
    if len(counts) != 3:
        raise ValueError("labels must be 0, 1, 2")
    return unit_from_sums(np.stack([z[labels == g].sum(axis=0) for g in range(3)]), counts, control_mean, cov)


def unit_from_means(means: np.ndarray, counts, control_mean, cov: np.ndarray | None = None,
                    n_control: int | None = None) -> dict:
    """The same from guide means (for synthetic calibration)."""
    counts = np.asarray(counts)
    return unit_from_sums(np.asarray(means, dtype=np.float64) * counts[:, None], counts, control_mean, cov, n_control)


ANCHOR = 3.0      # T2e: the whitened gene response must be >= 3 x its own noise length in both strata of a pair


DETERMINED = 3.0  # T2f: the within-gene axis is used only if s1 >= 3 x the noise length of a private response


def determined(p_w: np.ndarray, counts: np.ndarray) -> bool:
    """Largest singular value of the whitened 3 x P private responses >= DETERMINED x sqrt(P mean_g (1/n_g + 1/n_sib))."""
    n = np.asarray(counts, dtype=float)
    noise = np.sqrt(p_w.shape[1] * np.mean(1 / n + 1 / (n.sum() - n)))
    return float(np.linalg.svd(p_w, compute_uv=False)[0]) >= DETERMINED * noise


def anchored(d_w: np.ndarray, counts: np.ndarray, n_control) -> bool:
    """||d|| (whitened, unit per-cell noise per coordinate) >= ANCHOR x sqrt(P (1/N + 1/n_control))."""
    if n_control is None:
        return False
    return float(np.linalg.norm(d_w)) >= ANCHOR * np.sqrt(len(d_w) * (1 / counts.sum() + 1 / n_control))


def _cos_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """3 x 3 cosines between the rows of a and b; NaN where a row has (near) zero length."""
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (a @ b.T) / np.outer(na, nb)
    out[~((na > EPS)[:, None] & (nb > EPS)[None, :])] = np.nan
    return np.clip(out, -1.0, 1.0)


def nt_direction(d: np.ndarray):
    n = np.linalg.norm(d)
    return d / n if n > EPS else None


def within_axis(p: np.ndarray):
    """First right singular vector of the 3 x P private responses, or None if unidentified."""
    _, s, vt = np.linalg.svd(p, full_matrices=False)
    if s[0] <= EPS or (len(s) > 1 and s[0] <= s[1] * (1 + 1e-8)):
        return None
    return vt[0]


def off(p: np.ndarray, axis: np.ndarray) -> np.ndarray:
    return p - np.outer(p @ axis, axis)


def off_span(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """p minus its projection on span(a, b) (Gram-Schmidt; b dropped if collinear with a)."""
    out = off(p, a)
    b2 = b - (b @ a) * a
    n = np.linalg.norm(b2)
    return off(out, b2 / n) if n > 1e-10 else out


def centred_cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine of centred triples along the last axis (works on (..., 3))."""
    a = a - a.mean(axis=-1, keepdims=True)
    b = b - b.mean(axis=-1, keepdims=True)
    na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (a * b).sum(axis=-1) / (na * nb)
    return np.where((na > EPS) & (nb > EPS), np.clip(out, -1, 1), np.nan)


def common_index(programmes: dict, s, t):
    common = np.intersect1d(programmes[s], programmes[t])
    pos_s = {n: i for i, n in enumerate(programmes[s])}
    pos_t = {n: i for i, n in enumerate(programmes[t])}
    return np.array([pos_s[c] for c in common], dtype=int), np.array([pos_t[c] for c in common], dtype=int)


def pair_terms(a: dict, b: dict, i_s: np.ndarray, i_t: np.ndarray) -> dict:
    """Per statistic for one stratum pair: a 3 x 3 cosine matrix (T1, T2b, T2c; entry [g, h] compares guide g of s with
    guide h of t) or the two strength triples (T2a). None where the statistic is undefined for this pair."""
    p_s, p_t = a["p"][:, i_s], b["p"][:, i_t]
    d_s, d_t = a["d"][i_s], b["d"][i_t]
    if a["cov"] is not None and b["cov"] is not None:      # one whitening for the pair: the mean of the two covariances
        W = whitener((a["cov"][np.ix_(i_s, i_s)] + b["cov"][np.ix_(i_t, i_t)]) / 2)
        p_s, p_t, d_s, d_t = p_s @ W, p_t @ W, d_s @ W, d_t @ W
    out = {"T1": _cos_matrix(p_s, p_t)}
    u_s, u_t = nt_direction(d_s), nt_direction(d_t)
    if u_s is not None and u_t is not None:
        out["T2a"] = (p_s @ u_s, p_t @ u_t)
        out["T2b"] = _cos_matrix(off(p_s, u_s), off(p_t, u_t))
    else:
        out["T2a"] = out["T2b"] = None
    q_s, q_t = within_axis(p_s), within_axis(p_t)
    out["T2c"] = _cos_matrix(off(p_s, q_s), off(p_t, q_t)) if q_s is not None and q_t is not None else None
    if q_s is not None and q_t is not None and u_s is not None and u_t is not None:
        out["T2d"] = _cos_matrix(off_span(p_s, q_s, u_s), off_span(p_t, q_t, u_t))
    else:
        out["T2d"] = None
    out["T2e"] = out["T2d"] if (out["T2d"] is not None and a["cov"] is not None and b["cov"] is not None
                                and anchored(d_s, a["counts"], a["n_control"]) and anchored(d_t, b["counts"], b["n_control"])) else None
    out["T2f"] = out["T2c"] if (out["T2c"] is not None and a["cov"] is not None and b["cov"] is not None
                                and determined(p_s, a["counts"]) and determined(p_t, b["counts"])) else None
    for k in ("T1", "T2b", "T2c", "T2d", "T2e", "T2f"):
        if out[k] is not None and not np.isfinite(out[k]).all():
            out[k] = None
    return out


def _permutations(rng: np.random.Generator, draws: int) -> np.ndarray:
    return np.argsort(rng.random((draws, 3)), axis=1)


def gene_test_pairs(pair_units: dict, rng: np.random.Generator, draws: int = 10000) -> dict:
    """`gene_test` when every stratum pair has its own representation (the common-membership sensitivity, §4.2):
    pair_units maps (s, t) -> (unit_s, unit_t), both already on the same programmes. The pairing permutations and the
    signs are drawn once per stratum and shared by every pair that contains it, as in `gene_test`."""
    keys = sorted({k for pair in pair_units for k in pair})
    perms = {k: _permutations(rng, draws) for k in keys}
    signs = {k: rng.choice(np.array([-1.0, 1.0]), size=draws) for k in keys}
    terms = {}
    for pair, (a, b) in pair_units.items():
        n = len(a["p"][0])
        terms[pair] = pair_terms(a, b, np.arange(n), np.arange(n))
    return _aggregate(terms, sorted(pair_units), perms, signs, draws)


def gene_test(units: dict, programmes: dict, rng: np.random.Generator, draws: int = 10000, pairs=None) -> dict:
    """Observed statistics of one gene over its strata and their pairing-null draws.

    units: stratum key -> unit dict; programmes: stratum key -> array of programme names; pairs: optional list of
    (s, t) to use (default all). Returns per statistic: 'obs', 'null' (draws,), 'pairs' (used), and for T1 / T2b / T2c
    'guide_obs' (3,), 'guide_null' (draws, 3). A statistic with no usable pair is NaN with an empty null."""
    keys = sorted(units)
    pairs = list(pairs) if pairs is not None else list(combinations(keys, 2))
    perms = {k: _permutations(rng, draws) for k in keys}
    signs = {k: rng.choice(np.array([-1.0, 1.0]), size=draws) for k in keys}
    terms = {pair: pair_terms(units[pair[0]], units[pair[1]], *common_index(programmes, *pair)) for pair in pairs}
    return _aggregate(terms, pairs, perms, signs, draws)


def _aggregate(terms: dict, pairs: list, perms: dict, signs: dict, draws: int) -> dict:
    identity = np.arange(3)
    out = {}
    for stat in STATISTICS:
        used = [pair for pair in pairs if terms[pair][stat] is not None]
        if stat == "T2a":
            used = [pair for pair in used if np.isfinite(centred_cos(*terms[pair]["T2a"]))]
        if not used:
            out[stat] = dict(obs=np.nan, null=np.array([]), pairs=0)
            continue
        if stat == "T2a":
            obs = np.mean([centred_cos(*terms[pair]["T2a"]) for pair in used])
            null = np.mean([centred_cos(np.take_along_axis(np.broadcast_to(terms[pair]["T2a"][0], (draws, 3)), perms[pair[0]], 1),
                                        np.take_along_axis(np.broadcast_to(terms[pair]["T2a"][1], (draws, 3)), perms[pair[1]], 1))
                            for pair in used], axis=0)
            flip = np.mean([signs[pair[0]] * signs[pair[1]] * centred_cos(*terms[pair]["T2a"]) for pair in used], axis=0)
            out[stat] = dict(obs=float(obs), null=null, pairs=len(used), null_flip=flip)
            continue
        guide_obs = np.mean([terms[pair][stat][identity, identity] for pair in used], axis=0)
        guide_null = np.mean([terms[pair][stat][perms[pair[0]], perms[pair[1]]] for pair in used], axis=0)
        guide_flip = np.mean([(signs[pair[0]] * signs[pair[1]])[:, None] * terms[pair][stat][identity, identity][None, :]
                              for pair in used], axis=0)
        out[stat] = dict(obs=float(guide_obs.mean()), null=guide_null.mean(axis=1), pairs=len(used),
                         guide_obs=guide_obs, guide_null=guide_null, null_flip=guide_flip.mean(axis=1),
                         guide_null_flip=guide_flip)
    return out


def permutation_p(observed: float, null: np.ndarray) -> float:
    """One-sided (large values) p with the observed value counted: (1 + #{null >= observed}) / (1 + B)."""
    null = np.asarray(null, dtype=float)
    if not np.isfinite(observed) or not len(null):
        return np.nan
    return float((1 + np.sum(null >= observed - 1e-12)) / (1 + len(null)))


def panel_test(results: list, stat: str) -> dict:
    """Panel: the mean over genes (with the statistic defined) of the observed value against the mean of draw b (draws
    independent across genes), under the pairing null ('p') and, where the statistic has one, the sign-flip null ('p_flip');
    'p_iut' = max of the two (the intersection-union rule of §7.2)."""
    rows = [r[stat] for r in results if np.isfinite(r[stat]["obs"])]
    if not rows:
        return dict(genes=0, obs=np.nan, p=np.nan, p_flip=np.nan, p_iut=np.nan)
    obs = float(np.mean([r["obs"] for r in rows]))
    null = np.mean(np.stack([r["null"] for r in rows]), axis=0)
    out = dict(genes=len(rows), obs=obs, p=permutation_p(obs, null), null_mean=float(null.mean()),
               null_sd=float(null.std(ddof=1)))
    if "null_flip" in rows[0]:
        flip = np.mean(np.stack([r["null_flip"] for r in rows]), axis=0)
        out.update(p_flip=permutation_p(obs, flip), flip_sd=float(flip.std(ddof=1)))
        out["p_iut"] = max(out["p"], out["p_flip"])
    else:
        out.update(p_flip=np.nan, p_iut=out["p"])
    return out


def triple_test(triples: dict, rng: np.random.Generator, draws: int = 10000, pairs=None) -> dict:
    """N2a-KD: recurrence of a centred per-guide triple (e.g. knockdown) across strata under the pairing null and the
    sign-flip null (each stratum's centred triple times a random sign).

    triples: stratum key -> length-3 array (guide numbers 0, 1, 2), only strata where it is defined (informative);
    the statistic is the mean over stratum pairs of the cosine of the centred triples."""
    keys = sorted(k for k, v in triples.items() if np.all(np.isfinite(v)))
    pairs = [pr for pr in (list(pairs) if pairs is not None else list(combinations(keys, 2)))
             if pr[0] in keys and pr[1] in keys and np.isfinite(centred_cos(triples[pr[0]], triples[pr[1]]))]
    if not pairs:
        return dict(obs=np.nan, null=np.array([]), pairs=0)
    perms = {k: _permutations(rng, draws) for k in keys}
    signs = {k: rng.choice(np.array([-1.0, 1.0]), size=draws) for k in keys}
    obs = float(np.mean([centred_cos(triples[a], triples[b]) for a, b in pairs]))
    null = np.mean([centred_cos(np.take_along_axis(np.broadcast_to(np.asarray(triples[a], float), (draws, 3)), perms[a], 1),
                                np.take_along_axis(np.broadcast_to(np.asarray(triples[b], float), (draws, 3)), perms[b], 1))
                    for a, b in pairs], axis=0)
    flip = np.mean([signs[a] * signs[b] * centred_cos(triples[a], triples[b]) for a, b in pairs], axis=0)
    return dict(obs=obs, null=null, pairs=len(pairs), null_flip=flip)


def f4_holm(panel_entries: dict) -> dict:
    """The confirmatory family F4 (protocol §7.3): Holm over the panel tests' **intersection-union** p-values.

    panel_entries: test name -> a `panel_test` result (must carry 'p_iut'). Returns per test the raw intersection-union
    p, the Holm-adjusted p and whether it rejects at 0.05. A test whose p is undefined counts as p = 1."""
    raw = {k: (float(v["p_iut"]) if v.get("p_iut") is not None and np.isfinite(v["p_iut"]) else 1.0)
           for k, v in panel_entries.items()}
    order = sorted(raw, key=lambda k: raw[k])
    adjusted, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * raw[k]))
        adjusted[k] = running
    return {k: dict(p_iut=raw[k], p_holm=adjusted[k], rejects=adjusted[k] <= 0.05) for k in panel_entries}


def depth_reading(primary: dict, depth: dict, identical=("N2a_KD",)) -> dict:
    """Decision 102 (a reporting amendment): the depth-adjusted counterpart of F4 beside the primary decision.

    primary, depth: `f4_holm` results over the same four tests (the depth one a descriptive Holm whose N2a-KD p is the
    primary's, identical by construction); `depth` entries may carry 'available' = False when the depth-adjusted panel
    statistic is undefined (an unavailable counterpart is not a non-rejection). Returns per test both raw intersection-
    union p-values, both Holm p-values and the category: 'rejects in both', 'depth-sensitive' (primary rejects, the
    counterpart does not), 'reverse discordance' (only the counterpart rejects), 'no rejection', 'depth counterpart
    unavailable', or for the tests in `identical` 'identical (not applicable)'."""
    out = {}
    for k, p in primary.items():
        d = depth[k]
        row = dict(p_iut_primary=p["p_iut"], p_holm_primary=p["p_holm"], rejects_primary=bool(p["rejects"]),
                   p_iut_depth=d["p_iut"], p_holm_depth=d["p_holm"], rejects_depth=bool(d["rejects"]))
        if k in identical:
            row["category"] = "identical (not applicable)"
        elif not d.get("available", True):
            row["category"] = "depth counterpart unavailable"
        elif p["rejects"] and d["rejects"]:
            row["category"] = "rejects in both"
        elif p["rejects"]:
            row["category"] = "depth-sensitive"
        elif d["rejects"]:
            row["category"] = "reverse discordance"
        else:
            row["category"] = "no rejection"
        out[k] = row
    return out
