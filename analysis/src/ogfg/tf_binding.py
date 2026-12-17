"""Explicit interval and provenance rules for exploratory K562 TF ChIP evidence.

All intervals in this module are 0-based half-open. ENCODE representative
peaks can have a K562 contributor without the representative coordinates
being a K562 peak, so those records are kept separate from exact narrowPeak.
"""
from __future__ import annotations

import re
from collections import defaultdict

import pandas as pd


def overlap_bp(start1: int, end1: int, start2: int, end2: int) -> int:
    return max(0, min(int(end1), int(end2)) - max(int(start1), int(start2)))


def guide_intervals(row) -> tuple[int, int, int, int]:
    """Convert the project's 1-based inclusive guide table exactly once."""
    spacer_start, spacer_end = int(row["spacer_start"]), int(row["spacer_end"])
    pam_start, pam_end = int(row["pam_start"]), int(row["pam_end"])
    if spacer_end - spacer_start != 19 or pam_end - pam_start != 2:
        raise ValueError("Expected a 20 nt spacer and 3 nt PAM")
    start0, end0 = min(spacer_start, pam_start) - 1, max(spacer_end, pam_end)
    if end0 - start0 != 23:
        raise ValueError("PAM must be immediately adjacent to the spacer")
    return spacer_start - 1, spacer_end, start0, end0


def symbol_from_target(target) -> str:
    """Resolve ENCODE target identity, removing only explicit assay tags."""
    if isinstance(target, dict):
        target = target.get("label", "")
    target = str(target).rstrip("/").rsplit("/", 1)[-1]
    target = re.sub(r"-human$", "", target)
    target = re.sub(r"^(?:eGFP|EGFP|GFP|FLAG|HA|V5)-", "", target)
    return target.upper()


def motif_tf_symbols(name: str) -> set[str]:
    """Exact component names only: no assignment of TF families to members.

    A complex A::B supplies candidate A and B assays, but a single-component
    ChIP peak cannot itself prove occupancy by the heterodimer.
    """
    return {re.sub(r"\s*\(var\.[0-9]+\)$", "", item.strip(), flags=re.I).upper()
            for item in re.split(r"::|\|", str(name)) if item.strip()}


def binding_windows(guides: pd.DataFrame, flank: int = 500) -> pd.DataFrame:
    """All four guide intervals plus design TSS, with a fixed 500 bp flank."""
    windows = []
    for gene, rows in guides.groupby("gene", sort=True):
        if rows.chrom.nunique() != 1:
            raise ValueError(f"Multiple chromosomes for {gene}")
        intervals = [guide_intervals(r) for _, r in rows.iterrows()]
        left = min(x[2] for x in intervals)
        right = max(x[3] for x in intervals)
        if "crispick_tss" in rows:
            left = min(left, int(rows.crispick_tss.min()) - 1)
            right = max(right, int(rows.crispick_tss.max()))
        windows.append({"gene": gene, "chrom": rows.chrom.iloc[0],
                        "start0": max(0, left - flank), "end0": right + flank})
    return pd.DataFrame(windows)


def eligible_peak_files(records: list[dict]) -> list[dict]:
    """Select one replicated released hg38/GRCh38 IDR file per experiment.

    The rule is independent of peak contents and Hallmark responses. Prefer
    conservative IDR, then the modern IDR output, then optimal IDR. Within
    an output type prefer portal default, more biological replicates, newest
    creation date, then accession. Pseudoreplicate-only files are ineligible.
    """
    priority = {"conservative IDR thresholded peaks": 0,
                "IDR thresholded peaks": 1,
                "optimal IDR thresholded peaks": 2}
    grouped = defaultdict(list)
    for r in records:
        step = r.get("analysis_step_version", "")
        if isinstance(step, dict):
            step = step.get("@id", "")
        if (r.get("status") != "released" or r.get("assembly") != "GRCh38"
                or r.get("file_format") != "bed"
                or r.get("file_format_type") != "narrowPeak"
                or r.get("output_type") not in priority
                or len(set(r.get("biological_replicates", []))) < 2):
            continue
        if r["output_type"] == "IDR thresholded peaks" and "pseudoreplicated" in step:
            # ENCODE can give a pooled-pseudoreplicate file [1, 2] because
            # both biological samples contributed reads; that is not true
            # cross-biological-replicate IDR evidence.
            continue
        grouped[r["dataset"]].append(r)
    selected = []
    for group in grouped.values():
        # Stable chained sorting avoids inventing a numeric timestamp scale.
        group = sorted(group, key=lambda r: r["accession"])
        group.sort(key=lambda r: r.get("date_created", ""), reverse=True)
        group.sort(key=lambda r: (-int(bool(r.get("preferred_default"))),
                                  -len(set(r["biological_replicates"]))))
        group.sort(key=lambda r: priority[r["output_type"]])
        selected.append(group[0])
    return sorted(selected, key=lambda r: r["accession"])


def guide_peak_overlaps(guides: pd.DataFrame, peaks: pd.DataFrame) -> pd.DataFrame:
    columns = list(peaks.columns) + ["guide", "guide_id", "overlap_spacer_bp",
                                     "overlap_pam_inclusive_bp"]
    records = []
    for _, guide in guides.iterrows():
        spacer_s, spacer_e, full_s, full_e = guide_intervals(guide)
        local = peaks.loc[(peaks["gene"] == guide.gene) &
                          (peaks["chrom"] == guide.chrom)]
        for peak in local.to_dict("records"):
            bp = overlap_bp(full_s, full_e, peak["start0"], peak["end0"])
            if bp:
                records.append({**peak, "guide": guide.guide, "guide_id": guide.guide_id,
                                "overlap_spacer_bp": overlap_bp(spacer_s, spacer_e,
                                                               peak["start0"], peak["end0"]),
                                "overlap_pam_inclusive_bp": bp})
    return pd.DataFrame(records, columns=columns)
