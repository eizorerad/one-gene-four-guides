"""K562 envelope calibration, the depth-adjusted world's data path (design v2 §4; decision 207's gate).

`prepare_depth_with_controls` repeats the adjusted path of `scripts/29_run_depth_adjusted.prepare_crispri` (run
`20261017T180412Z_depth_adjusted_transfer_v1`): Hallmark set scores with the target excluded, each target's z
residualised on centred log2 UMI with calibration-only OLS slopes (`depth_adjust.residualise`), the per-target dictionary
of `alt_representation.target_dict` - and adds each target's NT cells (adjusted z, three pools, control-Guide labels) for
the outer model of `p4_k562_envelope` (frozen, unchanged; its `generating_model`, `control_indices` and
`outer_dataset` read only `groups` and `nt`). Its exactness against the historical adjusted comparison is the gate
before any depth replicate.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import alt_representation as ar
from .depth_adjust import residualise
from .io import load_cells, load_counts_csc, load_genes, load_yaml, read_gmt

GMT = "data/raw/msigdb/h.all.v2025.1.Hs.symbols.gmt"
SOURCE = "data/interim/K562_Day14_CRISPRi"


def prepare_depth_with_controls(root, seed=20260908, detection_fraction=0.01, programme_min_genes=10):
    """{target: adjusted per-target dictionary with `nt`} for the 16-target panel, in `prepare_crispri`'s arithmetic."""
    root = Path(root)
    metadata = load_cells(root / SOURCE)
    genes = load_genes(root / SOURCE)["gene"]
    cohort = load_yaml(root / "config/cohort.yml")["genes"]
    panel = sorted(cohort)
    for target in panel:
        observed = metadata.loc[metadata.target == target].groupby("Guide").size().to_dict()
        assert observed == {g["guide_id"]: g["cells_published"] for g in cohort[target]["guides"]}
    pool_all = ar.control_pools(metadata, seed)
    selected = (metadata.is_control | metadata.target.isin(panel)).to_numpy()
    meta = metadata.loc[selected].reset_index(drop=True)
    pool = pool_all.loc[selected].reset_index(drop=True)
    cal, con, eva = [np.flatnonzero(pool == p) for p in ("calibration", "construction", "evaluation")]
    counts = load_counts_csc(root / SOURCE)
    X = counts[:, selected].T.tocsr()
    del counts
    totals = meta.total_counts.to_numpy()
    assert np.array_equal(np.asarray(X.sum(axis=1)).ravel(), totals)
    hallmark = {p: set(m) for p, m in read_gmt(root / GMT).items()}
    gene_indices = np.flatnonzero(genes.isin(set.union(*hallmark.values()) | set(panel)))
    symbols = pd.Index(genes.iloc[gene_indices])
    X = X[:, gene_indices]
    usable = ar.measurable(X, cal, detection_fraction)
    Y = ar.log_normalise(X, totals)
    del X
    M, names = ar.membership_matrix(hallmark, symbols, usable)
    log2_umi = np.log2(totals.astype(np.float64))
    guides = meta.Guide.to_numpy()
    data = {}
    for target in panel:
        z, mask = ar.set_scores(Y, M, symbols.get_loc(target), cal, programme_min_genes)
        retained = np.asarray(names)[mask]
        z_adj, _, _ = residualise(z, log2_umi, cal)
        d = ar.target_dict(target, panel, meta, z_adj, retained, cal, con, eva)
        d["nt"] = {k: dict(z=z_adj[ix].astype(np.float64), guide=guides[ix]) for k, ix in (("cal", cal), ("con", con),
                                                                                            ("eva", eva))}
        data[target] = d
    return data, panel
