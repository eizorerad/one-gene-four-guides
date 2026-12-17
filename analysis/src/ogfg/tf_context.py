"""Join TF motif, exact reference ChIP peaks and guide-level evidence for notebook 10.

Motif coordinates are 1-based inclusive; ChIP coordinates are BED 0-based half-open.
These routines annotate sequence/interval evidence, not binding probabilities or causality.
"""
from __future__ import annotations

from itertools import combinations
import re

import numpy as np
import pandas as pd


def tf_symbols(value):
    """Split explicitly listed symbols; do not turn a family name into member TFs."""
    if pd.isna(value):
        return set()
    return {s.strip().upper() for s in re.split(r"::|[|;,]", str(value)) if s.strip()}


def intersect_bp(start1, end1, start0, end0):
    return max(0, min(int(end1), int(end0)) - max(int(start1) - 1, int(start0)))


def add_binding_support(overlaps, peaks, coverage):
    """Require the motif TF symbol and interval to match the exact K562 peak.

    A peak may merely intersect a motif or contain it fully: both are recorded.
    If a motif has multiple TF labels, support of any listed component is recorded,
    not proof of occupancy of the full complex. Source TFs remain explicit.
    """
    out = overlaps.copy()
    peak_groups = {(str(c), str(t).upper()): sub for (c, t), sub in
                   peaks.groupby(["chrom", "tf_symbol"], sort=False)}
    assayed = set(coverage.loc[coverage.n_downloaded_files > 0, "tf_symbol"].str.upper())
    rows = []
    for row in out.itertuples():
        names = tf_symbols(getattr(row, "tf_symbols", row.tf_name))
        matches, full, found_tfs = set(), set(), set()
        for name in names:
            sub = peak_groups.get((row.chrom, name))
            if sub is None:
                continue
            selected = sub.loc[(sub.start0 < row.end) & (sub.end0 >= row.start)]
            for p in selected.itertuples():
                matches.add(p.file_accession)
                found_tfs.add(name)
                if p.start0 <= row.start - 1 and p.end0 >= row.end:
                    full.add(p.file_accession)
        rows.append({"chip_supported": bool(matches), "chip_contains_motif": bool(full),
                     "chip_files": ";".join(sorted(matches)),
                     "chip_matching_tfs": ";".join(sorted(found_tfs)),
                     "chip_assayed_any_listed_tf": bool(names & assayed),
                     "chip_assayed_all_listed_tfs": bool(names) and names <= assayed})
    return pd.concat([out.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def motif_key(row):
    return f"{row.motif_id}|{row.chrom}:{row.start}-{row.end}:{row.strand}"


def jaccard_distance(left, right):
    """Two empty sets are uninformative, so return NaN rather than perfect agreement."""
    union = left | right
    return 1 - len(left & right) / len(union) if union else np.nan


def database_agreement(guides, motifs, overlaps):
    """Compare candidate TF labels only within the two databases' common coverage."""
    universes = {db: set().union(*(tf_symbols(v) for v in motifs.loc[motifs.database == db, "tf_symbols"]))
                 for db in ["JASPAR", "HOCOMOCO"]}
    common = universes["JASPAR"] & universes["HOCOMOCO"]
    rows = []
    for g in guides.itertuples():
        sets = {}
        for db in universes:
            sub = overlaps.loc[(overlaps.guide_id == g.guide_id) & (overlaps.database == db) &
                               (overlaps.p_value <= 1e-4) & (overlaps.overlap_pam_inclusive_bp > 0)]
            sets[db] = set().union(*(tf_symbols(v) for v in sub.tf_symbols)) & common
        j, h = sets["JASPAR"], sets["HOCOMOCO"]
        rows.append({"gene":g.gene, "guide":g.guide, "n_common_modelled_TFs":len(common),
                     "n_both_candidate_labels":len(j & h), "n_JASPAR_only_labels":len(j-h),
                     "n_HOCOMOCO_only_labels":len(h-j), "label_jaccard_distance":jaccard_distance(j,h),
                     "labels_both":";".join(sorted(j & h))})
    return pd.DataFrame(rows)


def build_overlap_tables(guides, supported):
    """Complete 64-guide and 96-pair tables, including empty-overlap guides."""
    supported = supported.copy()
    supported["motif_instance"] = [motif_key(r) for r in supported.itertuples()]
    output, pair_rows = [], []
    databases = ["JASPAR", "HOCOMOCO"]
    for threshold, tier in [(1e-4, "screen"), (1e-5, "strict")]:
        for database in databases:
            df = supported.loc[(supported.database == database) & (supported.p_value <= threshold) &
                               (supported.overlap_pam_inclusive_bp > 0)]
            groups = {g: sub for g, sub in df.groupby("guide_id")}
            sets, tfsets, chipsets = {}, {}, {}
            for r in guides.itertuples():
                sub = groups.get(r.guide_id, df.iloc[:0])
                sets[r.guide_id] = set(sub.motif_instance)
                tfsets[r.guide_id] = set().union(*(tf_symbols(getattr(x, "tf_symbols", x.tf_name))
                                                 for x in sub.itertuples()))
                chipsets[r.guide_id] = set(sub.loc[sub.chip_supported, "motif_instance"])
            for r in guides.itertuples():
                siblings = guides.loc[(guides.gene == r.gene) & (guides.guide_id != r.guide_id), "guide_id"]
                sibling_set = set().union(*(sets[s] for s in siblings))
                sub = groups.get(r.guide_id, df.iloc[:0])
                qcol = "q_bh_database_upper"
                output.append({"gene": r.gene, "guide": r.guide, "guide_id": r.guide_id,
                               "database": database, "tier": tier,
                               "n_motif_instances": len(sets[r.guide_id]),
                               "n_tf_labels": len(tfsets[r.guide_id]),
                               "n_chip_supported_instances": len(chipsets[r.guide_id]),
                               "n_unique_to_guide_instances": len(sets[r.guide_id] - sibling_set),
                               "n_bh_upper_le005": int(sub.loc[sub[qcol] <= .05, "motif_instance"].nunique()) if qcol in sub else np.nan,
                               "tf_labels": ";".join(sorted(tfsets[r.guide_id]))})
            for gene, subg in guides.groupby("gene", sort=True):
                for a, b in combinations(subg.sort_values("guide").itertuples(), 2):
                    left, right = sets[a.guide_id], sets[b.guide_id]
                    pair_rows.append({"gene": gene, "guide_a": a.guide, "guide_b": b.guide,
                                      "database": database, "tier": tier,
                                      "cut_distance_bp": abs(a.crispick_cut_position-b.crispick_cut_position),
                                      "same_strand": a.strand == b.strand,
                                      "n_shared_instances": len(left & right),
                                      "n_different_instances": len(left ^ right),
                                      "instance_jaccard_distance": jaccard_distance(left, right),
                                      "tf_label_jaccard_distance": jaccard_distance(tfsets[a.guide_id], tfsets[b.guide_id]),
                                      "chip_instance_jaccard_distance": jaccard_distance(chipsets[a.guide_id], chipsets[b.guide_id])})
    return supported, pd.DataFrame(output), pd.DataFrame(pair_rows)


def candidate_contrasts(guides, supported):
    """All changing motif overlaps for three explicitly post hoc contrasts.

    Weight = overlapped motif bases / motif length. Reporting a one-base geometry
    difference is not a claim that the bound protein responds discontinuously there.
    """
    definitions = [("CTBP1", "g4", ["g1", "g2", "g3"]),
                   ("PDHA1", "g3", ["g4"]), ("COTL1", "g2", ["g1", "g3", "g4"])]
    records = []
    for gene, focal, others in definitions:
        sub = supported.loc[(supported.gene == gene) & (supported.p_value <= 1e-4)].copy()
        for (database, instance), hit in sub.groupby(["database", "motif_instance"], sort=True):
            row = hit.iloc[0]
            widths = {r.guide: r.overlap_pam_inclusive_bp / (r.end-r.start+1) for r in hit.itertuples()}
            focal_overlap = widths.get(focal, 0)
            other_overlap = float(np.mean([widths.get(g, 0) for g in others]))
            if np.isclose(focal_overlap, other_overlap):
                continue
            records.append({"gene": gene, "focal": focal, "others": ";".join(others),
                            "database": database, "motif_id": row.motif_id, "tf_name": row.tf_name,
                            "tf_symbols": row.get("tf_symbols", row.tf_name),
                            "chrom": row.chrom, "start": row.start, "end": row.end,
                            "strand": row.strand, "p_value": row.p_value,
                            "q_bh_database_upper": row.get("q_bh_database_upper", np.nan),
                            "focal_overlap_fraction": focal_overlap, "other_mean_overlap_fraction": other_overlap,
                            "overlap_fraction_delta": focal_overlap-other_overlap,
                            "chip_supported": bool(hit.chip_supported.any()),
                            "chip_assayed_any_listed_tf": bool(hit.chip_assayed_any_listed_tf.any()),
                            "chip_matching_tfs": ";".join(sorted(set().union(*(tf_symbols(v) for v in hit.chip_matching_tfs)))),
                            "chip_files": ";".join(sorted(set().union(*(tf_symbols(v) for v in hit.chip_files))))})
    return pd.DataFrame(records)
