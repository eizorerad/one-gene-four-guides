"""C2's real-data adapter (protocol v4 §2): Class-W unit summaries -> the statistic's input, with no choice left open.

Per C2 gene and stratum, the unit's guide sums and counts, construction-NT mean `c` and `cov_nt` in one stored
representation ("primary" or "depth") of run `ms_classw_prepare`, programmes aligned BY NAME to the sorted Hallmark
names; then `p4_c2_world.vectors` with the panel metric. The analysis stops, naming the unit, on a missing programme, a
non-finite or non-positive-definite covariance, or guide cell counts that differ from the C2 layout (which would mean a
guide-order mismatch). Tested on synthetic fixtures only; it is not run on the real summaries before the freeze.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .p4_c2_world import vectors


def classw_units(npz_dir, index, layout, variant, names):
    """(units, cov, cells): `units[g]` a list over the gene's strata of dict(sums, counts, c, stratum); `cov` (S, P, P)
    the per-stratum mean of its C2 units' cov_nt; `cells[g]` (S_g, 3). `index` is the preparation run's
    units_index.csv; `names` the programme order to align to."""
    if variant not in ("primary", "depth"):
        raise ValueError(variant)
    names = list(names)
    units_of = index.drop_duplicates(["line", "pathway", "target"]).set_index(["line", "pathway", "target"]).unit
    files, units, cells = {}, [], []
    per_stratum = [[] for _ in layout.strata]
    for g, gene in enumerate(layout.genes):
        rows = []
        for j, s in enumerate(layout.stratum_idx[g]):
            line, pathway = layout.strata[s].split("_", 1)
            where = f"{gene} in {line} {pathway}"
            if (line, pathway) not in files:
                files[(line, pathway)] = np.load(Path(npz_dir) / f"{line}_{pathway}.npz", allow_pickle=False)
            f, k = files[(line, pathway)], int(units_of.loc[(line, pathway, gene)])
            have = list(f[f"u{k}_{variant}_programmes"])
            missing = [n for n in names if n not in have]
            if missing:
                raise ValueError(f"{where}: programmes missing: {missing}")
            order = [have.index(n) for n in names]
            counts = np.asarray(f[f"u{k}_counts"], float)
            if not np.array_equal(counts, np.asarray(layout.cells[g][j], float)):
                raise ValueError(f"{where}: guide counts {counts} differ from the layout's {layout.cells[g][j]}")
            cov = np.asarray(f[f"u{k}_{variant}_cov_nt"], float)[np.ix_(order, order)]
            if not np.isfinite(cov).all() or np.linalg.eigvalsh((cov + cov.T) / 2).min() <= 0:
                raise ValueError(f"{where}: cov_nt is not finite and positive definite")
            rows.append(dict(sums=np.asarray(f[f"u{k}_{variant}_sums"], float)[:, order], counts=counts,
                             c=np.asarray(f[f"u{k}_{variant}_c"], float)[order], stratum=int(s)))
            per_stratum[s].append(cov)
        units.append(rows)
        cells.append(np.asarray(layout.cells[g], float))
    if any(len(c) == 0 for c in per_stratum):
        raise ValueError("a stratum has no C2 unit")
    return units, np.stack([np.mean(c, axis=0) for c in per_stratum]), cells


def real_vectors(npz_dir, index, layout, variant, names):
    """The statistic's input from the real summaries: (X list of (S_g, 3, P), sigma2 per gene, cells)."""
    units, cov, cells = classw_units(npz_dir, index, layout, variant, names)
    X, sig2 = vectors(units, cov, "panel")
    return X, sig2, cells
