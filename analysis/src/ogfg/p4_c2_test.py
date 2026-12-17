"""C2's test as ONE call, every setting explicit (consultation 209: the module defaults still describe older procedures,
so no default may decide what the frozen test is).

    result = run_test(genes, strata_of, n_strata, sigma2, cells, weights, rng, Settings())

Steps, identical for the observation and every reference draw: shared axes selected against the cross-gene alignment
null (`select_recurrent_axes`), the statistic with those axes deprojected (`soft_recurrence_settings`), genes weighted
by `weights` (S_g - 1 in the protocol). The reference (`SignFlipReference`) plants the observation's selected axes and
its shrunk guide-common component and sign-flips the rest by stratum; **in every draw the selection is re-run** on the
draw. p = (1 + #{T* >= T}) / (1 + B). A selection that reaches `k_max` is flagged: the protocol declares such data
outside the admitted scope (the rank cap is a stated restriction of the null).

The settings here are the candidate's, not yet frozen; the freezing decision names the values.
"""
from dataclasses import asdict, dataclass

import numpy as np

from . import p4_c2_reference as ref
from . import p4_c2_statistic as st


@dataclass(frozen=True)
class Settings:
    lam: float = 1e-5
    k_max: int = 6
    n_rot: int = 20
    q: float = 0.95
    vproj: object = "profile"
    common: str = "shrunk"
    fit: str = "pooled"
    B: int = 4999


def statistic(genes, strata_of, n_strata, sigma2, cells, weights, rng, s):
    """(T, axes): the selection on `genes`, then the panel statistic with those axes deprojected."""
    axes = st.select_recurrent_axes(genes, strata_of, n_strata, rng, k_max=s.k_max, n_rot=s.n_rot, q=s.q,
                                    vproj=s.vproj, cells=cells)[0]
    _, per_gene = st.soft_recurrence_settings(genes, [{"lam": s.lam}], B=axes, sigma2=sigma2, vproj=s.vproj,
                                              cells=cells)
    w = np.asarray(weights, float)
    return float(per_gene[0] @ w / w.sum()), axes


def run_test(genes, strata_of, n_strata, sigma2, cells, weights, rng, s=Settings()):
    """The observation's T, its p-value against B reference draws (selection re-run in each), the selected axes and
    the cap flag, the null values, and the settings used."""
    T, axes = statistic(genes, strata_of, n_strata, sigma2, cells, weights, rng, s)
    R = ref.SignFlipReference(genes, strata_of, n_strata, axes=axes, common=s.common, fit=s.fit)
    null = np.array([statistic(R.draw(rng), strata_of, n_strata, sigma2, cells, weights, rng, s)[0]
                     for _ in range(s.B)])
    return dict(T=T, p=(1 + int((null >= T).sum())) / (1 + s.B), axes=axes, rank=len(axes),
                rank_at_cap=len(axes) >= s.k_max, null=null, settings=asdict(s))
