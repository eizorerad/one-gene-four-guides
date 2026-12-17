"""The masked accounting of one panel (decision 400 Amendment 1 §B and §E), as one function shared by L1's readings.

Given a panel's per-gene effect vector and its discoveries, a mask (columns) and its matched control masks, it returns
what the mask removes and how that compares with removing comparable genes:

* `hits_removed` / `hits_retained` — discoveries on / off the masked genes, with BH **kept over the original universe**
  (the discoveries are passed in already called; nothing is re-corrected here);
* `energy_share` — the share of the squared effect, target excluded, carried by the masked genes;
* one-sided Monte-Carlo p-values with ties counted **against** the observation, (1 + #{ref >= obs}) / (1 + B).

It reproduces, field for field, the accounting that `scripts/offfree/l1_transcriptome.py` wrote inline for run
`20261029T195745Z_of_l1_transcriptome`; `scripts/offfree/l1_depth.py` checks that bridge before using it.
"""
from __future__ import annotations

import numpy as np


def account(effect: np.ndarray, discoveries: np.ndarray, target_row: int, columns: np.ndarray,
            control_columns: list[np.ndarray]) -> dict:
    v = np.asarray(effect, dtype=np.float64).copy()
    hit = np.asarray(discoveries, dtype=bool).copy()
    if target_row >= 0:
        v[target_row] = 0.0
        hit[target_row] = False
    energy = float(v @ v)
    row = dict(hits=int(hit.sum()), energy=energy)
    columns = np.asarray(columns, dtype=np.int64)
    if len(columns) == 0:
        row["status"] = "mask empty - not evaluable"
        return row
    row["hits_removed"] = int(hit[columns].sum())
    row["hits_retained"] = int(hit.sum() - hit[columns].sum())
    row["energy_masked"] = float(v[columns] @ v[columns])
    row["energy_share"] = row["energy_masked"] / energy if energy > 0 else np.nan
    v2 = v * v
    shares = np.array([v2[c].sum() / energy if energy > 0 else np.nan for c in control_columns])
    removed = np.array([int(hit[c].sum()) for c in control_columns])
    row.update(status="evaluated",
               ref_energy_share_mean=float(np.nanmean(shares)),
               ref_energy_share_q95=float(np.nanquantile(shares, 0.95)),
               p_energy_share=(1 + int(np.nansum(shares >= row["energy_share"]))) / (1 + len(shares)),
               ref_hits_removed_mean=float(removed.mean()),
               ref_hits_removed_max=int(removed.max()),
               p_hits_removed=(1 + int((removed >= row["hits_removed"]).sum())) / (1 + len(removed)))
    row["_shares"], row["_removed"] = shares, removed
    return row
