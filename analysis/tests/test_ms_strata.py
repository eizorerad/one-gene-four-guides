"""Tests for the Mixscale series' stratum helpers (src/ogfg/ms_strata.py)."""
import numpy as np
import pandas as pd
import pytest

from ogfg import ms_strata as ms
from ogfg.external import POOL_MIN, smallest_pool


def toy_meta(nt_counts=(7, 5, 9), targets=None):
    rows = []
    for k, n in enumerate(nt_counts):
        rows += [dict(guide=f"NTg{k + 1}", gene="NT")] * n
    for target, counts in (targets or {"AAA": (4, 3, 5), "BBB": (2, 6)}).items():
        for k, n in enumerate(counts):
            rows += [dict(guide=f"{target}g{k + 1}", gene=target)] * n
    meta = pd.DataFrame(rows)
    meta["cell"] = [f"c{i}" for i in range(len(meta))]
    return meta.assign(Guide=meta.guide, target=meta.gene, is_control=meta.gene.eq("NT"))


def test_gate_matches_notebook13_at_the_course_budget():
    g = ms.gate({"calibration": 900, "construction": 840, "evaluation": 832})
    assert g["smallest_pool"] == 832 and g["admitted_B120"] and g["admitted_B60"]
    assert g["pool_needed_B120"] == pytest.approx(831.3887, abs=1e-3)
    assert int(np.ceil(g["pool_needed_B120"])) == POOL_MIN
    g = ms.gate({"calibration": 831, "construction": 831, "evaluation": 831})
    assert not g["admitted_B120"] and g["admitted_B60"] and g["inflation_B120"] > 0.015


def test_gate_at_60_60_is_the_sibling_value():
    g = ms.gate({"calibration": 612, "construction": 612, "evaluation": 612})
    assert g["pool_needed_B60"] == pytest.approx(612.4, abs=0.05) and not g["admitted_B60"]


def test_pools_cover_controls_disjointly_and_match_the_size_rule():
    meta = toy_meta()
    p = ms.pools(meta)
    rows = np.concatenate(list(p.values()))
    assert len(rows) == len(set(rows)) == int(meta.is_control.sum())
    assert meta.is_control.to_numpy()[rows].all()
    assert min(len(v) for v in p.values()) == smallest_pool([7, 5, 9])


def test_units_need_three_guides_reaching_the_budget():
    meta = toy_meta(targets={"AAA": (180, 181, 200), "BBB": (180, 179, 400), "CCC": (500, 500)})
    u = ms.units(meta).set_index("target")
    assert u.loc["AAA", "available_B120"] and not u.loc["BBB", "available_B120"] and not u.loc["CCC", "available_B120"]
    assert u.loc["BBB", "available_B60"] and not u.loc["CCC", "available_B60"]
    g = ms.guide_table(meta)
    assert g.set_index("Guide").guide_number.to_dict()["AAAg3"] == 2


def test_detection_counts_over_csc_columns(tmp_path):
    # genes x cells: 3 genes, 4 cells
    dense = np.array([[1, 0, 2, 0], [0, 0, 3, 1], [5, 1, 0, 0]], dtype=np.int32)
    from scipy import sparse
    m = sparse.csc_matrix(dense)
    m.indices.astype(np.int32).tofile(tmp_path / "counts_csc_i.int32.bin")
    m.indptr.astype(np.float64).tofile(tmp_path / "counts_csc_p.float64.bin")
    m.data.astype(np.int32).tofile(tmp_path / "counts_csc_x.int32.bin")
    assert ms.detection_counts(tmp_path, np.array([0, 2]), 3).tolist() == [2, 1, 1]
    assert ms.detection_counts(tmp_path, np.array([], dtype=int), 3).tolist() == [0, 0, 0]


def test_cross_replicate_duplicates():
    meta = pd.DataFrame(dict(cell=["01_02_03_1", "01_02_03_1", "04_05_06_1", "04_05_06_1"] * 5,
                             Guide=["Ag1", "Ag1", "Bg1", "Bg1"] * 5, Batch_info=["Rep1", "Rep2"] * 10))
    out = ms.cross_replicate_duplicates(meta)
    assert out["cross_replicate_same_guide_share"] == 1.0 and not out["cross_replicate_passed"]
    meta2 = meta.assign(Guide=[f"G{i}g1" for i in range(20)])
    assert ms.cross_replicate_duplicates(meta2)["cross_replicate_passed"]
