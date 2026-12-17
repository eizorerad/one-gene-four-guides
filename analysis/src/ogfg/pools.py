"""Control pool split (brief §5.3): intergenic control cells -> calibration / construction / evaluation,
stratified by control guide, seeded, fixed once and identical across arms and repetitions.

WARNING: this helper is NOT the split any result in this project uses, and it does not reproduce it.
Every notebook and run uses the split coded inline in `notebooks/01_real_data.ipynb` (saved as
`control_pools.csv.gz` in the notebook-10 source run); this function agrees with it on about a third
of the 15,188 control cells, i.e. chance level for three pools. Nothing calls it. Read the notebook-01
cell, not this file, for the split behind the results."""
from __future__ import annotations

import numpy as np
import pandas as pd


def split_control_pools(cells: pd.DataFrame, names: list[str], shares: list[float], seed: int,
                        guide_col: str = "Guide", control_col: str = "is_control") -> pd.DataFrame:
    """Return a DataFrame (cell, Guide, pool) for control cells only.
    Within each control guide, cells are shuffled with a guide-specific child seed and cut by cumulative shares
    (largest-remainder rounding so pool sizes sum to the guide's cells)."""
    assert abs(sum(shares) - 1.0) < 1e-6 and len(names) == len(shares)
    ctrl = cells.loc[cells[control_col]].copy()
    ss = np.random.SeedSequence(seed)
    out = []
    for k, (g, sub) in enumerate(sorted(ctrl.groupby(guide_col), key=lambda t: t[0])):
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(k,)))
        idx = rng.permutation(len(sub))
        n = len(sub)
        raw = np.array(shares) * n
        sizes = np.floor(raw).astype(int)
        rem = n - sizes.sum()
        for j in np.argsort(-(raw - sizes))[:rem]:
            sizes[j] += 1
        labels = np.repeat(names, sizes)
        pool = np.empty(n, dtype=object)
        pool[idx] = labels
        out.append(pd.DataFrame({"cell": sub["cell"].values, guide_col: g, "pool": pool}))
    return pd.concat(out, ignore_index=True)


def check_pools(pools: pd.DataFrame) -> dict:
    counts = pools.groupby(["Guide", "pool"]).size().unstack(fill_value=0)
    assert pools["cell"].is_unique, "a control cell appears in two pools"
    return {"per_pool": pools["pool"].value_counts().to_dict(), "per_guide_pool": counts}
