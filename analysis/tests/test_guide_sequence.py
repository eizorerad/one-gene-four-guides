"""Checks for src/ogfg/guide_sequence.py (notebook 01.7): composition, seed search, promoter lookup."""
import numpy as np
import pandas as pd
import pytest

from ogfg import guide_sequence as gs
from ogfg.sequence_scan import PromoterWindows

CODES = {"T": 0, "C": 1, "A": 2, "G": 3}


def as_codes(sequence):
    return np.array([CODES[b] if b in CODES else 4 for b in sequence], dtype=np.uint8)


def test_composition_counts_gc_cpg_and_repeats():
    # COTL1 g2: GC-rich; STK24 g2: a CAG-like repeat
    rich = gs.composition("CGGCGGGGATGGGAGCGCGG")
    assert rich["gc"] == pytest.approx(0.85) and rich["cpg"] == 4
    assert rich["longest_homopolymer"] == 4                      # GGGG
    repeat = gs.composition("AGCAGTAGCGGCAGCAGCGG")
    assert repeat["longest_repeat_3"] == 8 and repeat["longest_repeat_2"] == 3   # AGC repeated, not AG
    assert repeat["most_repeated_3mer_count"] >= 3
    plain = gs.composition("ATATATATATATATATATAT")
    assert plain["longest_repeat_2"] == 20 and plain["distinct_3mers"] == 2
    assert gs.composition("ACGTACGTACGTACGTACGT")["gc_seed"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        gs.composition("ACGT")


def test_seed_and_mismatch_split():
    spacer = "AAAACCCCGGGGTTTTACGT"
    assert gs.seed_of(spacer) == "CCGGGGTTTTACGT"[-12:] == spacer[-12:]
    assert gs.seed_of(spacer, 8) == spacer[-8:]
    assert gs.mismatch_split(spacer, spacer) == (0, 0)
    far = "TTTACCCCGGGGTTTTACGT"                                  # three changes in the first 8 bases
    assert gs.mismatch_split(spacer, far) == (0, 3)
    near = "AAAACCCCGGGGTTTTACGA"                                 # one change in the last base
    assert gs.mismatch_split(spacer, near) == (1, 0)
    with pytest.raises(ValueError):
        gs.mismatch_split(spacer, "ACGT")


def test_reverse_complement_and_codes():
    assert gs.reverse_complement("AACGT") == "ACGTT"
    assert gs.encode("TCAG") == 0b00011011
    codes = np.array([gs.encode("ACGT")], dtype=np.uint64)
    assert gs._reverse_complement_codes(codes, 4)[0] == gs.encode(gs.reverse_complement("ACGT"))
    for sequence in ["GGGG", "ACGTACGT", "TTTTCCCC"]:
        codes = np.array([gs.encode(sequence)], dtype=np.uint64)
        back = gs._reverse_complement_codes(codes, len(sequence))[0]
        assert back == gs.encode(gs.reverse_complement(sequence))


def test_pam_windows_finds_both_strands():
    spacer = "AAAACCCCGGGGTTTTACGT"
    plus = as_codes(spacer + "AGG")
    windows = gs.pam_windows(plus)
    assert list(windows["+"]) == [0] and not len(windows["-"])
    minus = as_codes("CCT" + gs.reverse_complement(spacer))
    windows = gs.pam_windows(minus)
    assert list(windows["-"]) == [0] and not len(windows["+"])


def test_scan_genome_finds_planted_sites_on_both_strands():
    spacer = "AAAACCCCGGGGTTTTACGT"
    other = "TTTTCCCCGGGGTTTTACGT"          # same seed, different 5' end: a seed site with distal mismatches
    filler = "T" * 60
    plus_site = spacer + "AGG"
    minus_site = "CCT" + gs.reverse_complement(other)
    genome = {"chr1": as_codes(filler + plus_site + filler + minus_site + filler)}
    counts, sites = gs.scan_genome(genome, {"g": spacer}, promoters=None)
    row = counts.set_index("guide_id").loc["g"]
    assert row.sites_plus == 1 and row.sites_minus == 1 and row.sites_genome == 2 and sites.empty

    tss = pd.DataFrame({"chrom": ["chr1"], "tss": [len(filler) + len(plus_site) + len(filler) + 12],
                        "strand": ["+"], "gene": ["NEAR"]})
    promoters = gs.PromoterIntervals(tss, half_width=40)
    counts, sites = gs.scan_genome(genome, {"g": spacer}, promoters=promoters)
    assert counts.set_index("guide_id").loc["g", "sites_in_promoters"] == 1
    assert len(sites) == 1 and sites.iloc[0].strand == "-" and sites.iloc[0].promoter_genes == "NEAR"
    assert sites.iloc[0].protospacer == other and sites.iloc[0].mismatches_outside_seed == 4
    # the recorded start is the 1-based start of the 23-nt window, as in sequence_scan
    assert sites.iloc[0].site_start == len(filler) + len(plus_site) + len(filler) + 1


def test_scan_genome_shares_sites_between_guides_with_the_same_seed():
    spacer = "AAAACCCCGGGGTTTTACGT"
    twin = "CCCCCCCCGGGGTTTTACGT"
    genome = {"chr1": as_codes("T" * 30 + spacer + "AGG" + "T" * 30)}
    counts = gs.scan_genome(genome, {"a": spacer, "b": twin})[0].set_index("guide_id")
    assert counts.loc["a", "sites_genome"] == 1 and counts.loc["b", "sites_genome"] == 1


def test_scan_genome_skips_windows_with_n():
    spacer = "AAAACCCCGGGGTTTTACGT"
    genome = {"chr1": as_codes("T" * 20 + "AAAACCCCGGGGTTTTACNT" + "AGG" + "T" * 20)}
    assert gs.scan_genome(genome, {"g": spacer})[0].sites_genome.sum() == 0


def test_scan_genome_agrees_with_the_promoter_scanner_of_notebook_01_5():
    rng = np.random.default_rng(7)
    spacer = "AAAACCCCGGGGTTTTACGT"
    background = "".join(rng.choice(list("ACGT"), 4000))
    sequence = background[:1000] + spacer + "AGG" + background[1000:2000] + spacer[:4] + "TTTT" + spacer[8:] + "TGG" \
        + background[2000:]
    genome = {"chr1": as_codes(sequence)}
    tss = pd.DataFrame({"chrom": "chr1", "tss": [1012, 2030], "strand": "+", "gene": ["A", "B"]})
    counts, sites = gs.scan_genome(genome, {"g": spacer}, promoters=gs.PromoterIntervals(tss, half_width=500))
    old = PromoterWindows(tss, genome, half_width=500).scan(spacer, max_mismatches=4)
    old = old.loc[[gs.mismatch_split(spacer, p)[0] == 0 for p in old.protospacer]]
    assert len(sites) == len(old) >= 2
    assert sorted(sites.site_start) == sorted(old.site_start)
    assert sorted(sites.protospacer) == sorted(old.protospacer)


def test_promoter_intervals_merge_and_report_every_gene():
    tss = pd.DataFrame({"chrom": "chr1", "tss": [1000, 1100, 5000, 1050], "strand": "+",
                        "gene": ["A", "A", "A", "B"]})
    promoters = gs.PromoterIntervals(tss, half_width=200)
    starts, ends, genes = promoters.by_chrom["chr1"]
    assert list(zip(starts, ends, genes)) == [(800, 1300, "A"), (850, 1250, "B"), (4800, 5200, "A")]
    assert promoters.genes_at("chr1", np.array([1000, 1290, 4900, 3000])) == [["A", "B"], ["A"], ["A"], []]
    assert list(promoters.contains("chr1", np.array([1000, 3000, 5200]))) == [True, False, True]
    assert not promoters.contains("chr2", np.array([1000]))[0]
