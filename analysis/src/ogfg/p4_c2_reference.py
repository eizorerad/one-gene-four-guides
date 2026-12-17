"""C2's reference distribution: a composite null that keeps every recurrent component and sign-flips the rest by stratum.

Consultation 208 (both advisors) found the earlier composite bootstrap omitted the NON-recurrent variation of
decision 205's null - it regenerated only fitted means plus NT-only cell noise - and could not represent recurrent
nuisance of rank above k (round 11, `20261027T001041Z_p4_c2_design11`: structured non-recurrence 0.087-0.095 and
three-axis nuisance 1.000 against an oracle near 0.05-0.07).

This reference regenerates the non-recurrent part from the data themselves:

1. **Recurrent part, planted fixed.** Per gene, one strength profile pooled over its strata gives the fitted means
   `M_s = a a^T X_s`; from the residuals, shared recurrent axes are found among the `k_max` leading shared residual
   directions and a guide-common component along `m = (I - P_a) 1`. Each is planted only in proportion to its
   cross-stratum moment (pooled over genes, weights S_g - 1), shrunk per gene by its sampling variance. `k_max`
   (K_fit) is separate from the statistic's deprojection rank (k_score), as consultation 208 advised.
2. **Non-recurrent remainder, sign-flipped.** Everything else - cell noise, the shared NT anchor, non-recurrent
   departures, stratum-to-stratum strength fluctuation - is multiplied by ONE random sign per STRATUM, shared by every
   gene in that stratum. That keeps the within-stratum structure (which guide carries a departure, per-guide noise),
   keeps each anchor shared across the genes of its stratum, and destroys any recurrence of what remains - which is
   what C2 tests.

It is exact only if the planted recurrent part were known and the remainder sign-symmetric; with an estimated recurrent
part it is approximate, and its validity is what admission measures. Smoke check before this module (2026-10-27): its
null mean and spread matched the oracle's on clean, structured non-recurrence (sd 0.0022 vs 0.0023) and three-axis
nuisance (centre +0.021 / +0.025 vs +0.025 / +0.024) panels.
"""
import numpy as np

from . import p4_c2_statistic as st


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


class SignFlipReference:
    """Fit once on the observed panel; `draw(rng)` returns one null dataset with the same layout."""

    def __init__(self, genes, strata_of, n_strata, k_max=6, axes=None, common="shrunk", fit="pooled"):
        """`fit` (consultation 209, Kimi): "pooled" holds fixed the projection on ONE strength profile pooled over the
        gene's strata, as the statistic fits it; "stratum" holds fixed each stratum's OWN rank-one fit (its own guide
        strengths along its own gene direction), so that stratum-to-stratum variation of strength ratios - part of
        decision 205's null - stays in the fixed part instead of being sign-flipped. With a gene direction that recurs,
        flipping it breaks the pooled fit's orthogonality constraint, and the pooled version then never rejects
        (rounds 14-15: 0.000 against an oracle of 0.04)."""
        if fit not in ("pooled", "stratum"):
            raise ValueError(f"unknown fit {fit}")
        self.strata_of, self.n_strata = strata_of, n_strata
        G, P = genes[0].shape[1:]
        fits, rows, ms = [], [], []
        for X in genes:
            Z = X.transpose(1, 0, 2).reshape(G, -1)
            a = np.linalg.eigh(Z @ Z.T)[1][:, -1]
            if fit == "pooled":
                M = a[None, :, None] * np.einsum('i,sip->sp', a, X)[:, None, :]
            else:
                U, sv, Vt = np.linalg.svd(X, full_matrices=False)          # per stratum: (S, G, G), (S, G), (S, G, P)
                M = sv[:, :1, None] * U[:, :, :1] * Vt[:, :1, :]
            fits.append(M); rows.append(X - M); ms.append(1.0 - a * a.sum())
        S_g = np.array([X.shape[0] for X in genes], float)
        w = S_g - 1
        planted = [np.zeros((G, P)) for _ in genes]
        self.axes_planted = 0
        # `axes` (round 13): plant exactly the axes the statistic's selection rule chose; otherwise (round 12) the
        # k_max leading shared residual directions, each planted if its cross-stratum moment is positive
        B = (st.shared_subspace(np.concatenate([D.reshape(-1, P) for D in rows])[None], k_max)
             if axes is None else axes)
        for b in B:
            Y = [D @ b for D in rows]
            mom, _ = cross_stratum_moment([y @ y.T / G for y in Y], w, strata_of, n_strata)
            if mom > 0 or axes is not None:
                mom = max(mom, 0.0)
                self.axes_planted += 1
                for g, y in enumerate(Y):
                    v = y.var(axis=0, ddof=1).mean() / S_g[g]
                    planted[g] += np.outer(y.mean(axis=0) * mom / (mom + v), b)
        Zs = [np.einsum('i,sip->sp', m, D - planted[g][None]) / max(m @ m, 1e-12)
              for g, (D, m) in enumerate(zip(rows, ms))]
        tau, _ = cross_stratum_moment([z @ z.T / P for z in Zs], w * np.array([m @ m for m in ms]),
                                      strata_of, n_strata)
        # `common`: "shrunk" plants the guide-common component in proportion to its estimated signal share; "full"
        # plants each gene's whole persistent pattern along m - tried in round 14 because the shrunk version left a
        # mild-imbalance leak (round 13: 0.088 vs an oracle of 0.063), on the expectation that the soft projection
        # removes most of what lies along m. It does not: see below.
        # Two further plantings were tried on planted data and removed (smoke checks, 2026-10-27, lab notebook): planting
        # sqrt(tau / (tau + v_g)) of the mean ("moment", matching the expected recurrent moment) and a posterior draw
        # (the shrunk mean plus a fresh N(0, tau v_g / (tau + v_g)) pattern per draw) both repaired the offset leak but
        # took in the alternative - reference centre +0.49 and +0.62 oracle SD under power - because at equal strengths
        # the alternative lies along m too and dominates the pooled tau. "full" never fired, not even under power
        # (round 14, `20261027T103426Z_p4_c2_design14`): the noise in the mean becomes a recurrent pattern.
        if common not in ("shrunk", "full"):
            raise ValueError(f"unknown common planting {common}")
        self.common_planted = bool(tau > 0) or common == "full"
        if self.common_planted:
            for g, z in enumerate(Zs):
                share = 1.0 if common == "full" else tau / (tau + z.var(axis=0, ddof=1).mean() / S_g[g])
                planted[g] += np.outer(ms[g], z.mean(axis=0) * share)
        self.fixed = [M + planted[g][None] for g, M in enumerate(fits)]
        self.remainder = [D - planted[g][None] for g, D in enumerate(rows)]

    def draw(self, rng):
        eps = rng.choice([-1.0, 1.0], size=self.n_strata)       # one sign per stratum, shared by all its genes
        return [F + eps[idx][:, None, None] * R for F, R, idx in zip(self.fixed, self.remainder, self.strata_of)]
