"""Checks for src/ogfg/ctcf_features.py (CTCF task, decision 300 §3)."""
import gzip

import numpy as np
import pandas as pd

from ogfg import ctcf_features as cf


def peaks(rows):
    return pd.DataFrame(rows, columns=["chrom", "start", "end", "signal", "p_log10", "q_log10", "summit"])


def test_read_narrowpeak_summit(tmp_path):
    path = tmp_path / "p.bed.gz"
    with gzip.open(path, "wt") as h:
        h.write("chr1\t100\t300\t.\t1000\t.\t20.5\t-1\t4.6\t50\n")
        h.write("chr1\t500\t600\t.\t1000\t.\t5.0\t-1\t4.6\t-1\n")
    table = cf.read_narrowpeak(path)
    assert table.summit.tolist() == [150, 550]
    assert table.signal.tolist() == [20.5, 5.0]


def test_consensus_merges_overlaps_and_counts_support():
    a = peaks([("chr1", 100, 200, 5.0, -1, 2, 150), ("chr1", 1000, 1100, 3.0, -1, 2, 1050)])
    b = peaks([("chr1", 180, 260, 9.0, -1, 2, 220), ("chr1", 1100, 1200, 4.0, -1, 2, 1150)])   # touches, no overlap
    c = peaks([("chr2", 10, 20, 1.0, -1, 2, 15)])
    table = cf.consensus({"A": a, "B": b, "C": c})
    assert len(table) == 4
    first = table.iloc[0]
    assert (first.start, first.end, first.support, first.max_signal, first.summit) == (100, 260, 2, 9.0, 220)
    assert bool(first.A) and bool(first.B) and not bool(first.C)
    assert first.summit_experiment == "B"
    assert table.loc[table.chrom == "chr1", "support"].tolist() == [2, 1, 1]


def test_overlap_bp_counts_union_once():
    iv = pd.DataFrame({"chrom": ["chr1", "chr1", "chr2"], "start": [10, 15, 10], "end": [20, 30, 50]})
    assert cf.overlap_bp(iv, "chr1", 0, 100) == 20
    assert cf.overlap_bp(iv, "chr1", 18, 22) == 4
    assert cf.overlap_bp(iv, "chr1", 30, 40) == 0


def test_nearest_interval_signed_by_gene_strand():
    iv = pd.DataFrame({"chrom": ["chr1", "chr1"], "start": [100, 1000], "end": [200, 1100]})
    assert cf.nearest_interval(iv, "chr1", 150, "+")["distance"] == 0
    assert cf.nearest_interval(iv, "chr1", 300, "+")["distance"] == -101        # nearest base 199, upstream on +
    assert cf.nearest_interval(iv, "chr1", 300, "-")["distance"] == 101         # downstream on a - gene
    assert cf.nearest_interval(iv, "chr1", 900, "+")["distance"] == 100
    assert np.isnan(cf.nearest_interval(iv, "chr9", 1, "+")["distance"])


def test_between_and_hic_annotations():
    iv = pd.DataFrame({"chrom": ["chr1"] * 3, "summit": [50, 150, 250]})
    assert len(cf.between(iv, "chr1", 200, 40)) == 2
    domains = pd.DataFrame({"chrom1": ["chr1", "chr1"], "x1": [0, 1000], "x2": [1000, 3000],
                            "chrom2": ["chr1", "chr1"], "y1": [0, 1000], "y2": [1000, 3000]})
    assert cf.domain_edges_between(domains, "chr1", 500, 2000) == 1
    assert cf.same_domain(domains, "chr1", 1200, 2500)
    assert not cf.same_domain(domains, "chr1", 500, 1500)
    loops = pd.DataFrame({"chrom1": ["chr1"], "x1": [100], "x2": [200], "chrom2": ["chr1"], "y1": [5000], "y2": [5100]})
    assert cf.loop_anchors(loops, "chr1", 150, 160) == 1 and cf.loop_anchors(loops, "chr1", 5050, 6000) == 1
    assert cf.loop_anchors(loops, "chr1", 300, 4000) == 0


def test_read_bedpe_skips_headers(tmp_path):
    path = tmp_path / "d.bedpe.gz"
    with gzip.open(path, "wt") as h:
        h.write("#chr1\tx1\tx2\tchr2\ty1\ty2\n# juicer\n10\t5\t9\t10\t5\t9\t.\n")
    table = cf.read_bedpe(path)
    assert table.chrom1.tolist() == ["chr10"] and table.x2.tolist() == [9]


def test_orientation_helpers():
    assert cf.motif_points_toward("+", site=100, target=200) == "target"
    assert cf.motif_points_toward("-", site=100, target=200) == "away"
    assert cf.motif_points_toward("-", site=300, target=200) == "target"
    assert cf.relative_strand("+", "-") == "opposite"
    assert cf.consensus_log2([2.0, 4.0, np.nan, 8.0]) == 2.0
    assert cf.zero_based(10, 20) == (9, 20)
    assert cf.signed_distance(110, 100, "-") == -10


def test_any_overlap_matches_overlap_bp():
    rng = np.random.default_rng(2)
    starts = rng.integers(0, 10_000, 300)
    iv = pd.DataFrame({"chrom": rng.choice(["chr1", "chr2"], 300), "start": starts, "end": starts + rng.integers(1, 400, 300)})
    q_start = rng.integers(0, 10_000, 500)
    q = pd.DataFrame({"chrom": rng.choice(["chr1", "chr2", "chr3"], 500), "start": q_start, "end": q_start + rng.integers(1, 50, 500)})
    got = cf.any_overlap(q.chrom, q.start, q.end, iv)
    want = np.array([cf.overlap_bp(iv, c, s, e) > 0 for c, s, e in zip(q.chrom, q.start, q.end)])
    assert np.array_equal(got, want)


def test_merge_own_counts_a_base_once_per_experiment():
    p = peaks([("chr1", 10, 50, 1.0, -1, 2, 30), ("chr1", 40, 60, 2.0, -1, 2, 45), ("chr1", 100, 110, 1.0, -1, 2, 105)])
    m = cf.merge_own(p)
    assert m[["start", "end"]].values.tolist() == [[10, 60], [100, 110]]


def test_coverage_regions_matches_per_base_support():
    rng = np.random.default_rng(13)
    sets = {}
    for name in "ABC":
        starts = rng.integers(0, 2_000, 40)
        sets[name] = peaks([("chr1", int(s), int(s + rng.integers(5, 120)), 1.0, -1, 2, int(s) + 2) for s in starts])
    for k in (1, 2, 3):
        regions = cf.coverage_regions(sets, min_support=k)
        profile = cf.support_profile(sets, "chr1", 0, 2_300)
        covered = np.zeros(2_300, dtype=bool)
        for s, e in zip(regions.start, regions.end):
            assert not covered[s:e].any()                      # regions are disjoint
            covered[s:e] = True
        np.testing.assert_array_equal(covered, profile >= k)    # exactly the bases with support >= k
        for r in regions.itertuples():
            window = profile[r.start:r.end]
            assert window.min() == r.min_support and window.max() == r.max_support


def test_coverage_regions_does_not_chain_support_across_distinct_sites():
    # A covers 0-100 and 200-300; B covers 90-210. A union merge would call 0-300 "supported by two";
    # only 90-100 and 200-210 are actually covered by both.
    sets = {"A": peaks([("chr1", 0, 100, 1.0, -1, 2, 50), ("chr1", 200, 300, 1.0, -1, 2, 250)]),
            "B": peaks([("chr1", 90, 210, 1.0, -1, 2, 150)])}
    regions = cf.coverage_regions(sets, min_support=2)
    assert regions[["start", "end"]].values.tolist() == [[90, 100], [200, 210]]
    assert cf.consensus(sets)[["start", "end"]].values.tolist() == [[0, 300]]      # the union definition it replaces


def test_each_support_level_must_be_computed_separately():
    """A run built at k=1 keeps flanks covered by one experiment, so filtering it by min_support is NOT the k=2 answer."""
    sets = {"A": peaks([("chr1", 0, 100, 1.0, -1, 2, 50)]),
            "B": peaks([("chr1", 40, 140, 1.0, -1, 2, 90)])}
    any_support = cf.coverage_regions(sets, min_support=1)
    two = cf.coverage_regions(sets, min_support=2)
    assert any_support[["start", "end"]].values.tolist() == [[0, 140]]      # one run, min_support 1 at its flanks
    assert any_support.min_support.tolist() == [1] and any_support.max_support.tolist() == [2]
    assert two[["start", "end"]].values.tolist() == [[40, 100]]             # the bases actually covered twice
    assert len(any_support.loc[any_support.min_support >= 2]) == 0          # the filter that must not be used


def test_window_mean_0_reports_an_absent_chromosome_as_missing():
    class Track:
        chroms = {"chr1": (0, 1000)}

        def values(self, chrom, start, end):
            return np.full(end - start, 2.0)

    assert cf.window_mean_0(Track(), "chr1", 10, 20) == 2.0
    assert np.isnan(cf.window_mean_0(Track(), "chrM", 10, 20))       # not zero: the track has no chrM
