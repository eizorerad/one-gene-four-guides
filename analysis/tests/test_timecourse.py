import numpy as np
import pandas as pd
import pytest

from ogfg import timecourse as tc


def toy_cohort():
    return {"AAA1": {"guides": [{"spacer": s, "guide_id": f"AAA1_{s}"} for s in ["ACGT", "CCGT", "GCGT", "TCGT"]]},
            "BBB2": {"guides": [{"spacer": s, "guide_id": f"BBB2_{s}"} for s in ["AAAA", "CCCC", "GGGG", "TTTT"]]}}


def test_cohort_table_labels_by_alphabetical_spacer():
    table = tc.cohort_table(toy_cohort())
    assert table.query("target == 'AAA1'").guide.tolist() == ["g1", "g2", "g3", "g4"]
    assert table.query("target == 'BBB2' and guide == 'g3'").spacer.item() == "GGGG"
    bad = toy_cohort()
    bad["AAA1"]["guides"].reverse()
    with pytest.raises(ValueError):
        tc.cohort_table(bad)


def test_match_cohort_by_spacer_and_report_other_library():
    table = tc.cohort_table(toy_cohort())
    labels = [*table.guide_id, "AAA1_GATTACAGATT", "INTERGENIC_CONTROL_ACGTACGT", "ZZZ9_CATCAT"]
    matched = tc.match_cohort(labels * 3, table)
    assert len(matched) == 8 and (matched.label == table.guide_id.to_numpy()).all()
    assert matched.attrs["other_labels_of_cohort_targets"] == ["AAA1_GATTACAGATT"]


def test_match_cohort_fails_loudly():
    table = tc.cohort_table(toy_cohort())
    missing = [g for g in table.guide_id if g != "BBB2_GGGG"]
    with pytest.raises(ValueError, match="occurs under 0"):
        tc.match_cohort(missing, table)
    renamed = [*missing, "CCC3_GGGG"]                      # the spacer appears under another target
    with pytest.raises(ValueError, match="expected BBB2_GGGG"):
        tc.match_cohort(renamed, table)
    twice = [*table.guide_id, "DDD4_ACGT"]                 # a cohort spacer under two labels
    with pytest.raises(ValueError, match="2 labels"):
        tc.match_cohort(twice, table)
    with pytest.raises(ValueError):
        tc.split_label("AAA1_NOTDNA")


def test_sibling_z_matches_direct_pooled_computation():
    rng = np.random.default_rng(5)
    groups = [rng.normal(loc=i * 0.1, size=(30 + 10 * i, 6)) for i in range(4)]
    mean = np.array([g.mean(axis=0) for g in groups])
    square = np.array([(g ** 2).mean(axis=0) for g in groups])
    n = np.array([len(g) for g in groups], dtype=float)
    z = tc.sibling_z(mean, square, n, 1, [0, 2])
    pooled = np.vstack([groups[0], groups[2]])
    se = np.sqrt(groups[1].var(axis=0) / len(groups[1]) + pooled.var(axis=0) / len(pooled))
    assert np.allclose(z, (groups[1].mean(axis=0) - pooled.mean(axis=0)) / se)
    with pytest.raises(ValueError):
        tc.sibling_z(mean, square, n, 1, [1, 2])
