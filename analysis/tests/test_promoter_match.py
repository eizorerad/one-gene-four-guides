"""Checks for the promoter-window match search of module M4 (notebook 01.10, decision 036).

The fast search (packed 40-bit words, pigeonhole blocks, bucket indices, bit-shuffled gapped alignments) is
checked against a deliberately plain reference that only compares base codes, on a synthetic genome.
"""
import numpy as np
import pandas as pd
import pytest

from ogfg.promoter_match import (BULGE_REGION, PROX_BASES, SPACER_LENGTH, MatchIndex, alignment_mismatches,
                                 best_alignment, best_per_site, build_candidates, decode_word, encode_spacer,
                                 gene_tss_arrays, holm, match_class, matched_genes, merge_intervals,
                                 one_sided_p, pack_bases, seed_detail, selected, shuffled_spacer,
                                 spacer_codes, unpack_words)
from ogfg.sequence_scan import CODE, COMPLEMENT, LETTERS

BASES = "TCAG"


def synthetic(seed=7, length=30_000):
    """A random chromosome, a GENCODE-like TSS table on it, and the planted exact site of one spacer."""
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, 4, length).astype(np.uint8)
    codes[length - 300:length - 280] = 4                     # an N block, to check that it is skipped
    planted = "AGGTCATGCAACGTTGCAAC"
    start = 5_000                                            # plant spacer + NGG on the + strand
    codes[start:start + 20] = spacer_codes(planted)
    codes[start + 20:start + 23] = [CODE["T"], CODE["G"], CODE["G"]]
    tss = pd.DataFrame([("chrS", 5_050, "+", "GENE1"), ("chrS", 5_400, "+", "GENE1"),
                        ("chrS", 5_900, "-", "GENE2"), ("chrS", 20_000, "+", "GENE3"),
                        ("chrU", 100, "+", "GENEX")], columns=["chrom", "tss", "strand", "gene"])
    return {"chrS": codes}, tss, planted, start


def planted_genome(spacer, rng, spacing=400):
    """A chromosome carrying one planted variant of `spacer` per `spacing` bases, with its intended class.

    Every variant is written as a real 23-mer (protospacer + NGG or NAG) on one of the two strands, so the
    scanner has to find it the same way it finds a genomic site. For a DNA bulge the planted genomic segment
    is 21 bases (the extra base beyond the spacer-distal end is written too); for an RNA bulge it is 19.
    """
    s = spacer_codes(spacer)[::-1]                           # PAM-proximal order
    plan = []
    for n_mismatches in (0, 1, 2, 3, 4):                     # 4 mismatches must NOT be reported
        plan += [(0, 0, n_mismatches)] * 4
    for position in range(1, BULGE_REGION + 1):
        for kind in (1, 2):                                  # DNA and RNA bulge at every admissible position
            for n_mismatches in (0, 1, 2, 3):                # bulge + 3 mismatches must NOT be reported
                plan.append((kind, position, n_mismatches))
    first = 5                                                # leave the chromosome start outside the windows
    length = spacing * (len(plan) + first + 3)
    codes = rng.integers(0, 4, length).astype(np.uint8)
    expected = []
    for i, (kind, position, n_mismatches) in enumerate(plan):
        offset = spacing * (i + first)
        strand = i % 2
        pam_ngg = (i // 2) % 2 == 0
        j = SPACER_LENGTH - position if kind else -1
        if kind == 0:
            genomic = np.concatenate([s, [rng.integers(0, 4)]])
        elif kind == 1:                                      # DNA bulge: one extra genomic base at index j
            genomic = np.concatenate([s[:j], [(s[j] + 1 + rng.integers(0, 3)) % 4], s[j:]])
        else:                                                # RNA bulge: the spacer base at index j is lost
            genomic = np.concatenate([s[:j], s[j + 1:], rng.integers(0, 4, 2)])
        genomic = genomic.astype(np.uint8)[:SPACER_LENGTH + 1]
        for place in rng.choice(SPACER_LENGTH, n_mismatches, replace=False):
            genomic[place] = (genomic[place] + 1 + rng.integers(0, 3)) % 4
        proto = genomic[:SPACER_LENGTH][::-1]                # spacer orientation, position 1 first
        if strand == 0:
            codes[offset:offset + SPACER_LENGTH] = proto
            codes[offset + SPACER_LENGTH] = rng.integers(0, 4)
            codes[offset + SPACER_LENGTH + 1] = CODE["G"] if pam_ngg else CODE["A"]
            codes[offset + SPACER_LENGTH + 2] = CODE["G"]
            codes[offset - 1] = genomic[SPACER_LENGTH]
        else:
            codes[offset] = CODE["C"]
            codes[offset + 1] = CODE["C"] if pam_ngg else CODE["T"]
            codes[offset + 2] = rng.integers(0, 4)
            codes[offset + 3:offset + 23] = COMPLEMENT[proto[::-1]]
            codes[offset + 23] = COMPLEMENT[genomic[SPACER_LENGTH]]
        expected.append(dict(site_start=offset + 1, strand=strand, pam=0 if pam_ngg else 1,
                             kind=kind, position=position, planted_mismatches=n_mismatches))
    # TSS every 1,800 bases cover the planted region with +-1,000 windows; the chromosome start stays
    # outside every window, so the exact site planted there must not be reported at all.
    positions = list(range(spacing * first, length - spacing, 1800))
    tss = pd.DataFrame([("chrP", p, "+", "GENEP") for p in positions],
                       columns=["chrom", "tss", "strand", "gene"])
    outside = 120
    codes[outside:outside + SPACER_LENGTH] = s[::-1]
    codes[outside + SPACER_LENGTH:outside + SPACER_LENGTH + 3] = [CODE["T"], CODE["G"], CODE["G"]]
    return {"chrP": codes}, tss, pd.DataFrame(expected), outside + 1


def reference_rows(spacer, proximal, max_mismatches=3, max_bulge_mismatches=2):
    """Plain base-comparison reference: the (site, mismatches, bulge, position) rows the search must return.

    `proximal` is the (N, 21) uint8 matrix in PAM-proximal order. A site contributes its ungapped alignment
    when that is within budget and its best bulged alignment when that is within budget; among bulged
    alignments the fewest mismatches wins, then the most spacer-distal position, then DNA before RNA.
    """
    s = spacer_codes(spacer)[::-1]
    n = len(proximal)
    rows = []
    ungapped = (proximal[:, :SPACER_LENGTH] != s).sum(axis=1).astype(np.int16)
    for site in np.flatnonzero(ungapped <= max_mismatches):
        rows.append((int(site), int(ungapped[site]), 0, 0))
    mm = np.full(n, 127, np.int16)
    bulge = np.zeros(n, np.int8)
    position = np.zeros(n, np.int8)
    for pos in range(1, BULGE_REGION + 1):                   # 1 is the most spacer-distal position
        j = SPACER_LENGTH - pos
        for kind in (1, 2):
            if kind == 1:                                    # DNA bulge: genomic base j unpaired
                paired = np.concatenate([proximal[:, :j], proximal[:, j + 1:SPACER_LENGTH + 1]], axis=1)
                here = (paired != s).sum(axis=1).astype(np.int16)
            else:                                            # RNA bulge: spacer base j unpaired
                held = np.concatenate([s[:j], s[j + 1:]])
                here = (proximal[:, :SPACER_LENGTH - 1] != held).sum(axis=1).astype(np.int16)
            better = (here <= max_bulge_mismatches) & (here < mm)
            mm[better], bulge[better], position[better] = here[better], kind, pos
    for site in np.flatnonzero(mm <= max_bulge_mismatches):
        rows.append((int(site), int(mm[site]), int(bulge[site]), int(position[site])))
    return sorted(rows)


def reference_best(spacer, proximal, **budget):
    """One row per site, as `best_per_site` reports it: (mismatches, bulge, position) or -1 when no match."""
    out = np.full((len(proximal), 3), -1, np.int16)
    for site, mismatches, bulge, position in reference_rows(spacer, proximal, **budget):
        if out[site, 0] < 0:                                 # the rows are sorted, so the first one is best
            out[site] = (mismatches, bulge, position)
    return out


# ---------------------------------------------------------------------------- packing and small helpers
def test_encode_decode_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(50):
        spacer = "".join(rng.choice(list(BASES), SPACER_LENGTH))
        word = encode_spacer(spacer)
        assert decode_word(word) == spacer
        assert word < 1 << 40
        assert word & 3 == CODE[spacer[-1]]                  # PAM-proximal base in the lowest bits


def test_pack_unpack_matrix():
    rng = np.random.default_rng(2)
    bases = rng.integers(0, 4, (17, SPACER_LENGTH)).astype(np.uint8)
    assert np.array_equal(unpack_words(pack_bases(bases)), bases)


def test_spacer_codes_rejects_bad_input():
    with pytest.raises(ValueError):
        spacer_codes("ACGT")
    with pytest.raises(ValueError):
        spacer_codes("N" * SPACER_LENGTH)


def test_shuffled_spacer_keeps_composition():
    rng = np.random.default_rng(3)
    spacer = "AGGTCATGCAACGTTGCAAC"
    draws = [shuffled_spacer(spacer, rng) for _ in range(20)]
    assert all(sorted(d) == sorted(spacer) for d in draws)
    assert len(set(draws)) > 10                              # the permutation is not degenerate


def test_merge_intervals():
    starts, ends = merge_intervals([10, 0, 5, 100], [20, 4, 30, 110])
    assert starts.tolist() == [0, 100] and ends.tolist() == [30, 110]
    starts, ends = merge_intervals([], [])
    assert not len(starts)


def test_one_sided_p_and_holm():
    assert one_sided_p(5, np.array([0, 1, 2, 3])) == pytest.approx(1 / 5)
    assert one_sided_p(0, np.array([0, 1, 2, 3])) == pytest.approx(5 / 5)
    assert holm(np.array([0.01, 0.04, 0.5])).tolist() == pytest.approx([0.03, 0.08, 0.5])


def test_match_class_labels():
    assert match_class(0, 0) == "0-1 mismatches" and match_class(1, 0) == "0-1 mismatches"
    assert match_class(2, 0) == "2 mismatches" and match_class(3, 0) == "3 mismatches"
    assert match_class(1, 1) == "bulge" and match_class(0, 2) == "bulge"


# ---------------------------------------------------------------------------- alignments
def test_alignment_mismatches_handmade():
    spacer = "AGGTCATGCAACGTTGCAAC"
    s = spacer_codes(spacer)[::-1]                           # PAM-proximal order
    site = np.concatenate([s, [CODE["T"]]]).astype(np.uint8)
    assert alignment_mismatches(s, site, 0, 0) == 0
    # a DNA bulge one base from the spacer-distal end: insert a base at PAM-proximal index 19
    shifted = np.concatenate([s[:19], [CODE["G"]], s[19:]]).astype(np.uint8)
    assert alignment_mismatches(s, shifted, 1, 1) == 0
    # an RNA bulge: the spacer base at PAM-proximal index 19 has no partner
    squeezed = np.concatenate([s[:19], s[20:], [CODE["A"], CODE["C"]]]).astype(np.uint8)
    assert alignment_mismatches(s, squeezed, 2, 1) == 0
    assert alignment_mismatches(s, site, 1, BULGE_REGION + 1) is None    # outside the PAM-distal 10 nt


def test_best_alignment_prefers_ungapped_and_distal():
    spacer = "AGGTCATGCAACGTTGCAAC"
    s = spacer_codes(spacer)[::-1]
    exact = np.concatenate([s, [CODE["T"]]]).astype(np.uint8)
    assert best_alignment(spacer, exact) == dict(mismatches=0, bulge=0, position=0)
    bulged = np.concatenate([s[:19], [CODE["G"]], s[19:]]).astype(np.uint8)
    found = best_alignment(spacer, bulged)
    assert found["bulge"] == 1 and found["mismatches"] == 0 and 1 <= found["position"] <= BULGE_REGION
    far = np.concatenate([np.full(SPACER_LENGTH + 1, CODE["T"])]).astype(np.uint8)
    assert best_alignment("AGGTCATGCAACGTTGCAAC", far) is None


def test_seed_detail():
    spacer = "AGGTCATGCAACGTTGCAAC"
    s = spacer_codes(spacer)[::-1]
    exact = np.concatenate([s, [CODE["T"]]]).astype(np.uint8)
    assert seed_detail(spacer, exact, 0, 0) == dict(seed_mismatches=0, bulge_in_seed=False, seed_intact=True)
    broken = exact.copy()
    broken[0] = (broken[0] + 1) % 4                          # mismatch next to the PAM
    detail = seed_detail(spacer, broken, 0, 0)
    assert detail["seed_mismatches"] == 1 and not detail["seed_intact"]
    distal = exact.copy()
    distal[SPACER_LENGTH - 1] = (distal[SPACER_LENGTH - 1] + 1) % 4      # spacer position 1
    assert seed_detail(spacer, distal, 0, 0)["seed_intact"]
    # a bulge at the innermost admissible position falls inside the 12-nt seed window
    assert seed_detail(spacer, exact, 1, BULGE_REGION)["bulge_in_seed"]
    assert not seed_detail(spacer, exact, 1, 1)["bulge_in_seed"]


# ---------------------------------------------------------------------------- the candidate set
def test_candidates_are_anchored_at_the_lower_central_base():
    genome, tss, planted, start = synthetic()
    half_width = 1000
    candidates = build_candidates(genome, tss, chroms=("chrS",), half_width=half_width)
    assert len(candidates) > 100
    positions = np.sort(tss.loc[tss.chrom == "chrS", "tss"].unique()) - 1
    anchor0 = candidates.anchor_of() - 1
    assert np.abs(anchor0[:, None] - positions[None, :]).min(axis=1).max() <= half_width
    # the anchor is the leftmost genomic base of the 20-nt protospacer plus 9
    left = candidates.site_start.astype(np.int64) - 1 + np.where(candidates.strand == 0, 0, 3)
    assert np.array_equal(anchor0, left + 9)
    # PAM classes: NGG on the + strand means G at offset 22, NAG means A at offset 21
    seq = genome["chrS"]
    plus = candidates.strand == 0
    offset = candidates.site_start[plus].astype(np.int64) - 1
    assert (seq[offset + 22] == CODE["G"]).all()
    assert np.array_equal(candidates.pam[plus] == 0, seq[offset + 21] == CODE["G"])
    # no candidate uses an ambiguous base
    assert (candidates.bases() <= 3).all()


def test_candidate_enumeration_matches_a_plain_scan():
    genome, tss, planted, start = synthetic(seed=11, length=12_000)
    seq = genome["chrS"]
    half_width = 700
    candidates = build_candidates(genome, tss, chroms=("chrS",), half_width=half_width)
    positions = set(int(p) - 1 for p in tss.loc[tss.chrom == "chrS", "tss"].unique())
    expected = set()
    complement = {0: 2, 1: 3, 2: 0, 3: 1}
    for p in range(len(seq) - 22):
        for strand in (0, 1):
            if strand == 0:
                if not (seq[p + 22] == 3 and seq[p + 21] in (2, 3)):
                    continue
                proto = [int(b) for b in seq[p:p + 20]]
                anchor = p + 9
            else:
                if not (seq[p] == 1 and seq[p + 1] in (0, 1)):
                    continue
                proto = [complement[int(b)] for b in seq[p + 3:p + 23][::-1]] \
                    if 4 not in seq[p + 3:p + 23] else [4]
                anchor = p + 12
            if 4 in proto or not any(abs(anchor - t) <= half_width for t in positions):
                continue
            expected.add((p + 1, strand, "".join(LETTERS[np.array(proto)])))
    got = set(zip(candidates.site_start.tolist(), candidates.strand.tolist(),
                  candidates.protospacers(np.arange(len(candidates)))))
    assert got == expected


def test_gene_map_and_distances():
    genome, tss, planted, start = synthetic()
    candidates = build_candidates(genome, tss, chroms=("chrS",), half_width=1000)
    assert sorted(candidates.gene_names) == ["GENE1", "GENE2", "GENE3"]      # chrU is not scanned
    sites = np.arange(len(candidates))
    owner, gene, distance = candidates.genes_of(sites)
    table = gene_tss_arrays(tss, ("chrS",)).set_index("gene")
    rng = np.random.default_rng(5)
    for i in rng.choice(len(owner), 40, replace=False):
        name = candidates.gene_names[gene[i]]
        row = table.loc[name]
        anchor0 = int(candidates.anchor_of(owner[i])) - 1
        gaps = anchor0 - row.tss0
        assert np.abs(gaps).min() <= 1000
        assert int(distance[i]) == int(row.orientation * gaps[np.argmin(np.abs(gaps))])
    # restricting the half width only drops pairs
    narrow = candidates.genes_of(sites, half_width=200)
    assert len(narrow[0]) < len(owner)
    assert np.abs(narrow[2]).max() <= 200


# ---------------------------------------------------------------------------- the search
def test_search_finds_the_planted_site_exactly():
    genome, tss, planted, start = synthetic()
    candidates = build_candidates(genome, tss, chroms=("chrS",), half_width=1000)
    index = MatchIndex(candidates)
    hits = index.search(planted)
    exact = hits["site"][(hits["mismatches"] == 0) & (hits["bulge"] == 0)]
    assert len(exact) == 1
    assert int(candidates.site_start[exact[0]]) == start + 1
    assert candidates.strand[exact[0]] == 0 and candidates.pam[exact[0]] == 0
    assert candidates.protospacers(exact)[0] == planted
    assert "GENE1" in candidates.gene_names[matched_genes(candidates, hits, 1000)]


SPACERS = ["AGGTCATGCAACGTTGCAAC", "GCGCGCGGCGGCGGAGCGGC", "TTTTACCATGAAAGTCTTAC", "CGGCGGGGATGGGAGCGCGG"]


def _planted(spacer, seed=0):
    rng = np.random.default_rng(np.random.SeedSequence([987, seed]))
    genome, tss, plan, outside = planted_genome(spacer, rng)
    candidates = build_candidates(genome, tss, chroms=("chrP",), half_width=1000)
    return candidates, MatchIndex(candidates), plan, outside


@pytest.mark.parametrize("spacer", SPACERS)
def test_search_agrees_with_the_plain_reference(spacer):
    """The bit-level search must reproduce a plain base-comparison scan of every candidate, exactly."""
    candidates, index, plan, outside = _planted(spacer)
    proximal = candidates.pam_proximal(np.arange(len(candidates)))
    for query in [spacer, shuffled_spacer(spacer, np.random.default_rng(4))]:
        hits = index.search(query)
        got = sorted(zip(hits["site"].tolist(), hits["mismatches"].tolist(), hits["bulge"].tolist(),
                         hits["bulge_position"].tolist()))
        assert got == reference_rows(query, proximal), "the reported alignments differ"
        collapsed = best_per_site(hits)
        reference = reference_best(query, proximal)
        wanted = np.flatnonzero(reference[:, 0] >= 0)
        assert np.array_equal(collapsed["site"], wanted)
        assert np.array_equal(collapsed["mismatches"], reference[wanted, 0].astype(np.int8))
        assert np.array_equal(collapsed["bulge"], reference[wanted, 1].astype(np.int8))
        assert np.array_equal(collapsed["bulge_position"], reference[wanted, 2].astype(np.int8))


@pytest.mark.parametrize("spacer", SPACERS)
def test_a_bulge_row_never_hides_an_ungapped_match(spacer):
    """A site whose bulged alignment is better must still appear in the "no bulge" sub-definition."""
    candidates, index, plan, outside = _planted(spacer)
    proximal = candidates.pam_proximal(np.arange(len(candidates)))
    hits = index.search(spacer)
    ungapped = (proximal[:, :SPACER_LENGTH] != spacer_codes(spacer)[::-1]).sum(axis=1)
    wanted = set(np.flatnonzero(ungapped <= 3).tolist())
    mask = selected(hits, candidates.pam, max_mismatches=3, max_bulge_mismatches=-1, allow_bulge=False)
    assert set(hits["site"][mask].tolist()) == wanted
    hidden = {int(s) for s, b in zip(best_per_site(hits)["site"], best_per_site(hits)["bulge"]) if b}
    assert hidden & wanted, "the fixture no longer contains a site where a bulge beats the ungapped match"


@pytest.mark.parametrize("spacer", SPACERS)
def test_the_planted_variants_are_found_and_classified(spacer):
    """Every class the search is supposed to report is present, and the over-budget plants are absent."""
    candidates, index, plan, outside = _planted(spacer)
    hits = best_per_site(index.search(spacer))
    by_site = {int(candidates.site_start[s]): (int(m), int(b), int(p)) for s, m, b, p in
               zip(hits["site"], hits["mismatches"], hits["bulge"], hits["bulge_position"])}
    assert outside not in by_site, "a site outside every promoter window was reported"
    for row in plan.itertuples():
        admissible = (row.planted_mismatches <= 3) if row.kind == 0 else (row.planted_mismatches <= 2)
        if admissible:
            assert row.site_start in by_site, f"planted {row.kind}/{row.position} was not found"
            mismatches, bulge, position = by_site[row.site_start]
            # a planted variant can align better, or at an equally good other bulge position (a bulge
            # next to an identical base is degenerate), but never worse than it was built
            assert mismatches <= row.planted_mismatches
            assert (position == 0) if bulge == 0 else (1 <= position <= BULGE_REGION)
    found = plan.assign(found=[r.site_start in by_site for r in plan.itertuples()])
    assert found.groupby("kind").found.sum().to_dict()[0] >= 16                 # ungapped classes
    seen = {by_site[r.site_start][1] for r in plan.itertuples() if r.site_start in by_site}
    assert {0, 1, 2} <= seen, "no DNA bulge or no RNA bulge was reported"
    strands = {int(candidates.strand[s]) for s in hits["site"]}
    pams = {int(candidates.pam[s]) for s in hits["site"]}
    assert strands == {0, 1} and pams == {0, 1}
    # the over-budget plants: 4 ungapped mismatches, or a bulge with 3 mismatches, must not be reported
    over = plan[((plan.kind == 0) & (plan.planted_mismatches == 4))
                | ((plan.kind > 0) & (plan.planted_mismatches == 3))]
    reference = reference_best(spacer, candidates.pam_proximal(np.arange(len(candidates))))
    for row in over.itertuples():
        site = int(np.flatnonzero(candidates.site_start == row.site_start)[0])
        assert (row.site_start in by_site) == (reference[site, 0] >= 0)
    assert len(over) >= 24 and sum(r.site_start not in by_site for r in over.itertuples()) >= 12


@pytest.mark.parametrize("spacer", SPACERS)
def test_the_two_pigeonhole_schemes_agree(spacer):
    """The 4-blocks-of-5 pigeonhole and the PAM-proximal neighbourhood must return identical rows."""
    candidates, blocks, plan, outside = _planted(spacer)
    proximal = MatchIndex(candidates, scheme="proximal")
    for query in [spacer, shuffled_spacer(spacer, np.random.default_rng(9))]:
        a, b = blocks.search(query), proximal.search(query)
        for key in ("site", "mismatches", "bulge", "bulge_position"):
            assert np.array_equal(a[key], b[key]), key
    with pytest.raises(ValueError):
        proximal.search(spacer, max_mismatches=4)


def test_reference_agrees_with_best_alignment():
    candidates, index, plan, outside = _planted(SPACERS[0])
    proximal = candidates.pam_proximal(np.arange(len(candidates)))
    reference = reference_best(SPACERS[0], proximal)
    rng = np.random.default_rng(21)
    interesting = np.flatnonzero(reference[:, 0] >= 0)
    sample = np.concatenate([interesting, rng.choice(len(proximal), 150, replace=False)])
    for i in sample:
        slow = best_alignment(SPACERS[0], proximal[i])
        if reference[i, 0] < 0:
            assert slow is None
        else:
            assert slow == dict(mismatches=int(reference[i, 0]), bulge=int(reference[i, 1]),
                                position=int(reference[i, 2]))


def test_search_budgets_restrict_the_hits():
    candidates, index, plan, outside = _planted(SPACERS[0])
    full = index.search(SPACERS[0])
    ungapped = index.search(SPACERS[0], bulges=False)
    assert set(ungapped["site"].tolist()) < set(full["site"].tolist())
    assert (ungapped["bulge"] == 0).all()
    tight = index.search(SPACERS[0], max_mismatches=2, max_bulge_mismatches=-1, bulges=False)
    assert (tight["mismatches"] <= 2).all()
    assert set(tight["site"].tolist()) < set(ungapped["site"].tolist())
    assert len(matched_genes(candidates, full, 1000)) == 1
    assert len(matched_genes(candidates, full, 1000, max_mismatches=0, allow_bulge=False)) == 1


def test_proximal_region_is_the_gap_free_part():
    """The bulge filter is complete because the PAM-proximal 10 nt never carries a gap."""
    spacer = "AGGTCATGCAACGTTGCAAC"
    s = spacer_codes(spacer)[::-1]
    for position in range(1, BULGE_REGION + 1):
        j = SPACER_LENGTH - position
        assert j >= PROX_BASES
        site = np.concatenate([s[:j], [0], s[j:]]).astype(np.uint8)[:SPACER_LENGTH + 1]
        assert alignment_mismatches(s, site, 1, position) is not None
