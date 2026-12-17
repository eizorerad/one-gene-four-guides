"""C2's statistic: recurrence, with the spacer, of a guide's departure from the rank-one strength model.

Part 4, TASK §0 (owner directive of 2026-10-25): C2 needs a working test. This module holds the statistic the
planted-data rounds 1-5 converged on (`scripts/p4/c2_design_*.py`, runs `..._p4_c2_design*`), so that it can
be pinned by tests and used by the calibration and, after a freeze, by the real analysis. It holds no null and
no decision rule: those belong to the protocol.

For each gene g, stratum s and guide i let `X[g, s, i]` be the guide-to-control vector in P programme
coordinates. Per (gene, stratum) the best rank-1 approximation of the G x P block is removed - the
strength-only model, a common direction with free amplitudes - and optionally the k leading components shared
by all residuals (`shared_subspace`). The statistic is the mean over genes, guides and stratum pairs of the
**signed** cosine between the SAME guide's residuals in two different strata.

What it can and cannot see (run `20261026T110950Z_p4_c2_identifiability`):

* it is **not blind** to the equal-strength one-guide addition `X = (av, av + r, av)` with `r` recurring, the
  class the withdrawn T2d annihilated;
* it responds to **any** recurrent, guide-attached departure from the rank-one model. At G = 3 that includes a
  response affine in strength (a dose-dependent rotation), which is the same family as the one-guide addition
  from guide means, and the residual `(I - P_a) 1 u^T` that a guide-common departure `u` leaves when strengths
  are unequal and recur. A rejection is therefore not, by itself, evidence of a direction of the guide's own.

Signed and not absolute: `|cos|` does not respond to orientation (defect 3 of decision 203).
"""
import numpy as np


def unit_rows(A):
    """Rows scaled to unit length; rows of norm below 1e-12 become zero (and then contribute nothing)."""
    n = np.linalg.norm(A, axis=-1, keepdims=True)
    return np.divide(A, n, out=np.zeros_like(A, dtype=float), where=n > 1e-12)


def strength_residuals(X):
    """(genes, strata, G, P) -> residuals after the best rank-1 fit of every (gene, stratum) block.

    The leading right singular vector is taken from the G x G Gram matrix; the residual X - (X v) v^T does not
    depend on the sign of v."""
    X = np.asarray(X, dtype=float)
    G, P = X.shape[-2:]
    Xf = X.reshape(-1, G, P)
    vecs = np.linalg.eigh(np.einsum('rgp,rhp->rgh', Xf, Xf))[1]
    v = unit_rows(np.einsum('rgp,rg->rp', Xf, vecs[:, :, -1]))
    return (Xf - np.einsum('rgp,rp->rg', Xf, v)[:, :, None] * v[:, None, :]).reshape(X.shape)


def shared_subspace(D, k):
    """(k, P): the k leading right singular vectors of all unit-normalised residual rows."""
    if k == 0:
        return np.zeros((0, D.shape[-1]))
    U = unit_rows(D.reshape(-1, D.shape[-1]))
    return np.linalg.eigh(U.T @ U)[1][:, ::-1][:, :k].T


def deproject(D, B):
    """Remove the span of the rows of B (orthonormal) from every vector of D."""
    return D if B is None or len(B) == 0 else D - (D @ B.T) @ B


def recurrence(X, k=0):
    """Mean signed cosine of the same guide's residuals across all stratum pairs (balanced layout)."""
    D = strength_residuals(X)
    U = unit_rows(deproject(D, shared_subspace(D, k)))
    n, S, G, _ = U.shape
    total = sum(float(np.einsum('gip,gip->', U[:, s], U[:, t])) for s in range(S) for t in range(s + 1, S))
    return total / (S * (S - 1) / 2 * n * G)


# ---------------------------------------------------------------------------------------------------------------
# The soft-projected statistic (design rounds 6-7, decision 205), for the real, uneven layout.
#
# Decision 205 puts two classes into C2's null beyond strength-only: guide-exchangeable non-recurrent departures
# and a guide-common component. Under unequal recurrent strengths both leave the recurrent residual pattern
# `m = (I - P_a) 1`. With ONE strength profile `a` pooled over a gene's strata, `D_s = (I - P_a) X_s` is linear
# in the data and every member of both classes has expected cross-stratum agreement `E[D_s D_t^T] = c m m^T`
# (s != t), so each pair's agreement matrix is projected off `m m^T`. The projection is SOFT -
# `c = m^T G m / (|m|^4 + lambda)` - because a hard one is blind to `(av, av + r, av)`: at equal strengths the
# alternative tilts `a` into span{1, e_j}, making `M e_j` antiparallel to `m` (round 6, verified exactly). The
# mimic scales with |m|^2, so when `m` is not resolved there is little to remove.
#
# `lambda` may be fixed or set per gene from the sampling uncertainty of `m`: to first order
# E|dm|^2 = G (G - 1) sigma^2 lambda_1 / s^4, with lambda_1 the leading eigenvalue of the gene's stacked
# G x (S P) Gram matrix and s^2 = lambda_1 - S P sigma^2 its signal part (checked by simulation at S = 2, 6, 21:
# 0.0266 / 0.0088 / 0.0025 observed against 0.0268 / 0.0089 / 0.0025 predicted). With `c_se`, lambda_g =
# (c_se * se_m^2)^2, so `m` is removed in proportion to how well it is resolved relative to its noise.
# ---------------------------------------------------------------------------------------------------------------


def group_by_strata(genes):
    """List of per-gene arrays (S_g, G, P) -> {S: (n, S, G, P)} with the original gene order per group."""
    groups = {}
    for idx, Xg in enumerate(genes):
        groups.setdefault(Xg.shape[0], []).append(idx)
    return {S: (np.stack([genes[i] for i in ids]), ids) for S, (ids) in groups.items()}


def own_direction_off(X, D, a=None, weights=None):
    """(n, S, G, P) residuals D with each (gene, stratum) block's component along that block's OWN leading programme
    direction removed - the right singular vector of the uncentred X_s, i.e. the stratum's gene direction. Consultation
    209 / smoke check 2026-10-27: with a gene direction that recurs across strata, the pooled strength profile's
    estimation error and any stratum-to-stratum variation of strength ratios both leave residuals ALONG that direction,
    which recur and which a stratum sign-flip reference cannot reproduce; removing it per stratum deletes both exactly
    (noiselessly, for any strength ratios) at the cost of the part of an own direction parallel to the gene direction.

    The direction: with `a` (n, G) given, the strength-profile projection `sum_i a_i w_i X_s[i]` (w = `weights`, e.g.
    cell counts, shape (n, S, G); ones if None) - its noise is uncorrelated with the residual's when w_i is the inverse
    noise variance of guide i, so removing it creates no recurrent artifact; otherwise the leading right singular
    vector of X_s, whose noise is the residual's own and which, with recurrent directions, shifts the null by about
    one SD (smoke check, 2026-10-27)."""
    if a is None:
        Xf = X.reshape(-1, X.shape[-2], X.shape[-1])
        u = np.linalg.eigh(np.einsum('rgp,rhp->rgh', Xf, Xf))[1][:, :, -1]
        v = unit_rows(np.einsum('rgp,rg->rp', Xf, u)).reshape(X.shape[0], X.shape[1], -1)
    else:
        w = np.ones(X.shape[:3]) if weights is None else np.asarray(weights, float)
        v = np.einsum('ng,nsg,nsgp->nsp', a, w, X)
        v = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-300)
    return D - np.einsum('nsgp,nsp->nsg', D, v)[..., None] * v[:, :, None, :]


def soft_recurrence_settings(genes, settings, k=2, sigma2=1.0, weights=None, B=None, vproj=False, cells=None):
    """The soft-projected statistic for several projection settings at once; they share every step but the
    last. Each setting is {"lam": value} (fixed) or {"c_se": value} (per gene from the uncertainty of m).
    `sigma2` is the noise variance of a guide-mean coordinate, a scalar or one value per gene (real cell counts
    make it differ by gene); the normalisation then weights each gene by its inverse noise. `weights` (one per
    gene) combines the per-gene values into the panel value; None means equal weight. Round 8 showed equal weight
    costing most of the power on the real layout, where a two-strata gene has one noisy pair; weighting by the
    number of independent strata contrasts, S_g - 1, is the information-based alternative. `B` (axes x P,
    orthonormal rows) overrides `k`: the axes to deproject, e.g. from `select_recurrent_axes`. `vproj` removes from
    every residual block its stratum's own gene direction (`own_direction_off`): "svd" (or True) the leading right
    singular vector, "profile" the strength-profile projection weighted by `cells` (list of (S_g, G) cell counts; equal
    weights if None); the noise energy is then (P - 1).
    Returns (n_settings,) panel values and (n_settings, genes) per-gene values."""
    groups = group_by_strata(genes)
    G, P = genes[0].shape[1:]
    sig = np.broadcast_to(np.asarray(sigma2, float), (len(genes),))      # scalar or one value per gene
    resid, meta = {}, {}
    for S, (X, ids) in groups.items():
        Z = X.transpose(0, 2, 1, 3).reshape(X.shape[0], G, -1)
        w, V = np.linalg.eigh(np.einsum('gip,gjp->gij', Z, Z))
        a, lam1 = V[:, :, -1], w[:, -1]
        resid[S] = X - np.einsum('gi,gj,gsjp->gsip', a, a, X)
        if vproj == "profile":
            wts = None if cells is None else np.stack([cells[i] for i in ids])
            resid[S] = own_direction_off(X, resid[S], a=a, weights=wts)
        elif vproj:
            resid[S] = own_direction_off(X, resid[S])
        sg = sig[ids]
        meta[S] = (a, lam1, np.maximum(lam1 - S * P * sg, 1e-12), ids, sg)
    rows = np.concatenate([resid[S].reshape(-1, P) for S in resid])
    if B is None:
        B = shared_subspace(rows[None], k) if k else np.zeros((0, P))
    per_gene = np.empty((len(settings), len(genes)))
    for S, D in resid.items():
        D = deproject(D, B)
        a, lam1, s2, ids, sg = meta[S]
        m = 1.0 - a * a.sum(-1, keepdims=True)
        mm = (m ** 2).sum(-1)
        se2 = G * (G - 1) * sg * lam1 / s2 ** 2
        iu = np.triu_indices(S, 1)
        Gp = np.einsum('gsip,gtjp->gstij', D, D)[:, iu[0], iu[1]]          # (n, pairs, G, G)
        tr = np.trace(Gp, axis1=2, axis2=3)
        q = np.einsum('gi,gkij,gj->gk', m, Gp, m)
        for j, setting in enumerate(settings):
            lam_g = (setting["c_se"] * se2) ** 2 if "c_se" in setting else np.full(len(ids), float(setting["lam"]))
            coef = q / np.maximum(mm ** 2 + lam_g, 1e-30)[:, None]
            per_gene[j, ids] = (tr - coef * mm[:, None]).mean(axis=1) / ((G - 1) * (P - bool(vproj)) * sg)
    w = np.ones(len(genes)) if weights is None else np.asarray(weights, float)
    return per_gene @ w / w.sum(), per_gene


def soft_recurrence(genes, k=2, lam=1e-4, c_se=None, sigma2=1.0, return_genes=False):
    """C2's soft-projected recurrence statistic over an uneven panel.

    genes: list of arrays (S_g, G, P), S_g >= 2. Each gene contributes the mean over its stratum pairs, and genes
    are averaged with EQUAL weight (a 21-strata gene does not outweigh a 2-strata gene), normalised by the expected
    noise energy (G - 1) P sigma^2 of a residual block. `lam` fixed, or `c_se` for the per-gene rule above.
    """
    setting = {"c_se": c_se} if c_se is not None else {"lam": lam}
    values, per_gene = soft_recurrence_settings(genes, [setting], k=k, sigma2=sigma2)
    return (values[0], per_gene[0]) if return_genes else values[0]


# ---------------------------------------------------------------------------------------------------------------
# Adaptive selection of shared RECURRENT axes (design round 13). Round 12 showed a fixed k_score leaking when the
# shared recurrent nuisance has more axes (three axes: 0.152 against an oracle of 0.037) and a reference that planted
# noise axes on clean data. One rule, used identically by the statistic (axes deprojected), by the reference (axes
# planted) and inside every reference draw: candidates are the leading eigenvectors of the pooled SAME-GUIDE
# CROSS-STRATUM product matrix - directions of recurrence, not of variance, which the shared NT anchors dominate - and
# each is kept if its pooled cross-stratum moment exceeds z jackknife-over-strata standard errors.
# ---------------------------------------------------------------------------------------------------------------


def _pair_mean(Q, keep=None):
    idx = np.arange(Q.shape[0]) if keep is None else np.nonzero(keep)[0]
    if len(idx) < 2:
        return None
    sub = Q[np.ix_(idx, idx)]
    return (sub.sum() - np.trace(sub)) / (len(idx) * (len(idx) - 1))


def cross_stratum_moment(Qs, weights, strata_of, n_strata):
    """Pooled mean of off-diagonal stratum products (s != t) and its jackknife-over-strata SE."""
    def pooled(drop=None):
        num = den = 0.0
        for Q, w, idx in zip(Qs, weights, strata_of):
            v = _pair_mean(Q, None if drop is None else idx != drop)
            if v is not None:
                num += w * v
                den += w
        return num / den if den else 0.0
    full = pooled()
    jk = np.array([pooled(j) for j in range(n_strata)])
    return full, float(np.sqrt((n_strata - 1) / n_strata * ((jk - jk.mean()) ** 2).sum()))


def pooled_residuals(genes, vproj=False, cells=None):
    """Per gene, the residual (I - P_a) X_s after ONE strength profile pooled over its strata (and, with `vproj`,
    without each stratum's own gene direction, as the statistic computes it)."""
    G = genes[0].shape[1]
    out = []
    for X in genes:
        Z = X.transpose(1, 0, 2).reshape(G, -1)
        a = np.linalg.eigh(Z @ Z.T)[1][:, -1]
        D = X - np.einsum('i,j,sjp->sip', a, a, X)
        if vproj == "profile":
            w = None if cells is None else np.asarray(cells[len(out)], float)[None]
            D = own_direction_off(X[None], D[None], a=a[None], weights=w)[0]
        elif vproj:
            D = own_direction_off(X[None], D[None])[0]
        out.append(D)
    return out


def gene_cross_matrices(D):
    """(n, P, P): per gene, its same-guide cross-stratum product matrix sum_{s != t} sum_i d_si d_ti^T, weighted by
    S_g - 1 over its number of ordered pairs; genes grouped by strata count."""
    n, P = len(D), D[0].shape[2]
    out = np.empty((n, P, P))
    by_S = {}
    for g, d in enumerate(D):
        by_S.setdefault(d.shape[0], []).append(g)
    for S, ids in by_S.items():
        d = np.stack([D[g] for g in ids])                               # (m, S, G, P)
        tot = d.sum(axis=1)
        C = np.einsum('mip,miq->mpq', tot, tot) - np.einsum('msip,msiq->mpq', d, d)
        out[ids] = C * (S - 1) / max(S * (S - 1), 1)
    return (out + out.transpose(0, 2, 1)) / 2


def select_recurrent_axes(genes, strata_of, n_strata, rng, k_max=6, n_rot=30, q=0.95, residuals=None, vproj=False,
                          cells=None):
    """Shared recurrent axes: directions along which guides' residuals recur across strata AND that are ALIGNED ACROSS
    GENES beyond what independently oriented per-gene recurrence produces - decision 205's nuisance, "an axis shared by
    all genes", as opposed to an own direction, which belongs to one gene.

    Candidates: leading eigenvectors of the pooled same-guide cross-stratum product matrix. Threshold: the q-quantile of
    the j-th eigenvalue when each gene's cross-stratum matrix is transformed by its OWN random signed permutation of
    programme coordinates (orthogonal, so every gene's recurrence spectrum is kept and only cross-gene alignment is
    destroyed); keep the j-th axis while it exceeds that quantile. `strata_of` and `n_strata` are unused by this null
    and kept for a stable signature.

    History (all on planted data): an in-sample z-gate was useless - the candidates maximise agreement and scored z
    3.6-4.8 on pure noise; parallel analysis against stratum sign flips tested recurrence only and so deprojected own
    directions, which recur by definition (round 13: power at 0.40 fell to 0.52, the oracle with it); a breadth
    criterion (effective number of contributing genes) did not separate either, because many randomly oriented own
    directions project weakly onto any axis (n_eff 25-43 under the alternative, 35-67 under three-axis nuisance). The
    alignment null kept 0 axes under own directions at 0.25 and 0.40, exactly 3 at |cos| 0.99 under three-axis
    nuisance, and exactly those 3 when both were present. Returns (B, info)."""
    D = pooled_residuals(genes, vproj=vproj, cells=cells) if residuals is None else residuals
    # Factor form (2026-10-27, `scripts/p4/c2_select_factor_check.py`): gene g's matrix C_g = F_g^T diag(w_g) F_g with
    # rows [sum_s d_si (weight +c_g); d_si (weight -c_g)], c_g = (S - 1) / (S (S - 1)), exactly `gene_cross_matrices`;
    # a signed permutation of programme coordinates acts on F_g's columns, so the rotated panel sum is one product.
    # Same random stream and the same values as the direct form to floating-point accuracy (pinned by a test), 1.85x
    # faster.
    n, P = len(D), D[0].shape[2]
    blocks, lam, gid = [], [], []
    for g, d in enumerate(D):
        S, G = d.shape[0], d.shape[1]
        c = (S - 1) / max(S * (S - 1), 1)
        blocks += [d.sum(axis=0), d.reshape(-1, P)]
        lam += [np.full(G, c), np.full(S * G, -c)]
        gid.append(np.full(G * (S + 1), g))
    F, lam, gid = np.vstack(blocks), np.concatenate(lam), np.concatenate(gid)
    M = (F * lam[:, None]).T @ F
    vals, vecs = np.linalg.eigh((M + M.T) / 2)
    vals, vecs = vals[::-1][:k_max], vecs[:, ::-1][:, :k_max].T
    null = np.empty((n_rot, k_max))
    rows = np.arange(len(F))[:, None]
    for b in range(n_rot):
        perm = np.argsort(rng.random((n, P)), axis=1)
        sgn = rng.choice([-1.0, 1.0], size=(n, P))
        Ft = F[rows, perm[gid]] * sgn[gid]
        null[b] = np.linalg.eigvalsh((Ft * lam[:, None]).T @ Ft)[::-1][:k_max]
    thresh = np.quantile(null, q, axis=0)
    k = 0
    while k < k_max and vals[k] > thresh[k]:
        k += 1
    info = [dict(eigenvalue=float(v), null_q=float(th)) for v, th in zip(vals, thresh)]
    return (vecs[:k] if k else np.zeros((0, P))), info
