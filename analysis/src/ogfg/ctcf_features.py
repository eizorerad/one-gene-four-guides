"""Genomic CTCF features of the CTCF task (decision 300 §3): peaks, consensus, signal windows, Hi-C calls, orientation.

Coordinates: peak, bigWig and bedpe intervals are 0-based half-open, as in the files. Guide and TSS positions are
1-based (the project's convention); `zero_based` converts a 1-based inclusive window. "Downstream" follows the target
gene: higher coordinates for a + gene, lower for a - gene (as `ogfg.guide_context`).
"""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd

NARROWPEAK = ["chrom", "start", "end", "name", "score", "strand", "signal", "p_log10", "q_log10", "summit_offset"]


def zero_based(start_1: int, end_1: int) -> tuple[int, int]:
    """1-based inclusive [start, end] -> 0-based half-open [start - 1, end)."""
    return int(start_1) - 1, int(end_1)


def read_narrowpeak(path: str | Path) -> pd.DataFrame:
    """ENCODE narrowPeak (gzip or plain); adds the absolute 0-based summit."""
    table = pd.read_csv(path, sep="\t", header=None, names=NARROWPEAK, comment="#")
    summit = np.where(table.summit_offset >= 0, table.start + table.summit_offset, (table.start + table.end) // 2)
    return table.assign(summit=summit.astype(np.int64))[["chrom", "start", "end", "signal", "p_log10", "q_log10", "summit"]]


def consensus(peaks: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Union of overlapping peaks across experiments (keys); one row per merged interval.

    Columns: chrom, start, end, support (number of experiments with a peak in the interval), one boolean column per
    experiment, max_signal (largest signalValue), summit and summit_experiment (of the strongest contributing peak)."""
    names = list(peaks)
    frames = [p.assign(experiment=name) for name, p in peaks.items()]
    table = pd.concat(frames, ignore_index=True).sort_values(["chrom", "start", "end"], ignore_index=True)
    rows = []
    for chrom, group in table.groupby("chrom", sort=True):
        starts, ends = group.start.to_numpy(), group.end.to_numpy()
        running_end = np.maximum.accumulate(ends)
        new = np.ones(len(group), dtype=bool)
        new[1:] = starts[1:] >= running_end[:-1]            # half-open: touching intervals do not overlap
        cluster = np.cumsum(new) - 1
        for c, members in group.groupby(cluster, sort=True):
            strongest = members.loc[members.signal.idxmax()]
            row = {"chrom": chrom, "start": int(members.start.min()), "end": int(members.end.max()),
                   "support": int(members.experiment.nunique()), "max_signal": float(members.signal.max()),
                   "summit": int(strongest.summit), "summit_experiment": strongest.experiment}
            present = set(members.experiment)
            row.update({name: name in present for name in names})
            rows.append(row)
    return pd.DataFrame(rows)


def merge_own(peaks: pd.DataFrame) -> pd.DataFrame:
    """Merge one experiment's overlapping peaks, so a base is counted once per experiment."""
    rows = []
    for chrom, group in peaks.groupby("chrom", sort=True):
        group = group.sort_values("start")
        start = end = None
        for s, e in zip(group.start, group.end):
            if start is None:
                start, end = int(s), int(e)
            elif s <= end:
                end = max(end, int(e))
            else:
                rows.append((chrom, start, end))
                start, end = int(s), int(e)
        if start is not None:
            rows.append((chrom, start, end))
    return pd.DataFrame(rows, columns=["chrom", "start", "end"])


def coverage_regions(peaks: dict[str, pd.DataFrame], min_support: int = 2) -> pd.DataFrame:
    """Maximal runs of bases covered by peaks of at least `min_support` distinct experiments (decision 300, Amendment 1).

    Support is a property of the bases, not of a merged union: a region never inherits support from an experiment whose
    peak does not cover it, and a chain of pairwise overlaps cannot join distinct sites above the threshold. Columns:
    chrom, start, end (0-based half-open), min_support and max_support over the run, and `experiments` = the
    ';'-joined experiments contributing anywhere in the run."""
    merged = {name: merge_own(p) for name, p in peaks.items()}
    rows = []
    for chrom in sorted({c for m in merged.values() for c in m.chrom.unique()}):
        events = []
        for name, m in merged.items():
            sub = m.loc[m.chrom == chrom]
            for s, e in zip(sub.start, sub.end):
                events.append((int(s), 1, name))
                events.append((int(e), -1, name))
        events.sort(key=lambda x: (x[0], -x[1]))           # starts before ends at the same base
        active, run = set(), None
        position = events[0][0] if events else 0
        for pos, delta, name in events:
            if pos > position:                             # the stretch [position, pos) had the current active set
                if len(active) >= min_support:
                    if run is None:
                        run = [position, pos, len(active), len(active), set(active)]
                    else:
                        run[1] = pos
                        run[2] = min(run[2], len(active))
                        run[3] = max(run[3], len(active))
                        run[4] |= active
                elif run is not None:
                    rows.append((chrom, run[0], run[1], run[2], run[3], ";".join(sorted(run[4]))))
                    run = None
                position = pos
            active.add(name) if delta > 0 else active.discard(name)
        if run is not None:
            rows.append((chrom, run[0], run[1], run[2], run[3], ";".join(sorted(run[4]))))
    return pd.DataFrame(rows, columns=["chrom", "start", "end", "min_support", "max_support", "experiments"])


def support_profile(peaks: dict[str, pd.DataFrame], chrom: str, start: int, end: int) -> np.ndarray:
    """Number of distinct experiments covering each base of [start, end)."""
    count = np.zeros(max(end - start, 0), dtype=np.int16)
    for name, table in peaks.items():
        own = np.zeros(max(end - start, 0), dtype=bool)
        sub = table.loc[(table.chrom == chrom) & (table.start < end) & (table.end > start)]
        for s, e in zip(sub.start, sub.end):
            own[max(int(s), start) - start:min(int(e), end) - start] = True
        count += own
    return count


def overlap_bp(intervals: pd.DataFrame, chrom: str, start: int, end: int) -> int:
    """Bases of [start, end) covered by the union of the intervals (0-based half-open)."""
    sub = intervals.loc[(intervals.chrom == chrom) & (intervals.start < end) & (intervals.end > start)]
    covered = np.zeros(max(end - start, 0), dtype=bool)
    for s, e in zip(sub.start, sub.end):
        covered[max(s, start) - start:min(e, end) - start] = True
    return int(covered.sum())


def any_overlap(chroms, starts, ends, intervals: pd.DataFrame) -> np.ndarray:
    """For each query [start, end) on its chromosome, whether any interval overlaps it (vectorised, 0-based half-open)."""
    chroms, starts, ends = np.asarray(chroms), np.asarray(starts, dtype=np.int64), np.asarray(ends, dtype=np.int64)
    out = np.zeros(len(starts), dtype=bool)
    for chrom, group in intervals.groupby("chrom", sort=False):
        order = np.argsort(group.start.to_numpy(), kind="stable")
        s = group.start.to_numpy()[order]
        e_max = np.maximum.accumulate(group.end.to_numpy()[order])
        mask = chroms == chrom
        idx = np.searchsorted(s, ends[mask], side="left")          # intervals starting before the query's end
        ok = idx > 0
        hit = np.zeros(mask.sum(), dtype=bool)
        hit[ok] = e_max[idx[ok] - 1] > starts[mask][ok]
        out[mask] = hit
    return out


def signed_distance(position: int, reference: int, gene_strand: str) -> int:
    """position - reference, positive downstream of the reference along the gene."""
    return int(position - reference) if gene_strand == "+" else int(reference - position)


def nearest_interval(intervals: pd.DataFrame, chrom: str, position: int, gene_strand: str) -> dict:
    """The interval nearest to a 0-based position: signed distance (0 inside; + downstream) and the row's index."""
    sub = intervals.loc[intervals.chrom == chrom]
    if sub.empty:
        return {"distance": np.nan, "index": None}
    gap = np.where(position < sub.start, sub.start - position, np.where(position >= sub.end, position - sub.end + 1, 0))
    best = int(np.argmin(gap))
    row = sub.iloc[best]
    if gap[best] == 0:
        distance = 0
    else:
        edge = row.start if position < row.start else row.end - 1
        distance = signed_distance(int(edge), position, gene_strand)
    return {"distance": int(distance), "index": sub.index[best]}


def between(intervals: pd.DataFrame, chrom: str, a: int, b: int, column: str = "summit") -> pd.DataFrame:
    """Rows whose `column` position lies strictly between a and b (either order)."""
    lo, hi = min(a, b), max(a, b)
    return intervals.loc[(intervals.chrom == chrom) & (intervals[column] > lo) & (intervals[column] < hi)]


def window_mean_0(track, chrom: str, start: int, end: int) -> float:
    """Mean of a bigWig over a 0-based half-open window; bases without an item count as missing (NaN if none).

    A chromosome the track does not contain (chrM in the ENCODE signal files) is missing coverage, never zero."""
    if chrom not in track.chroms:
        return float("nan")
    values = track.values(chrom, max(start, 0), end)
    covered = np.isfinite(values)
    return float(values[covered].mean()) if covered.any() else float("nan")


def consensus_log2(values: list[float], pseudo: float = 0.0) -> float:
    """Median over experiments of log2(mean fold change); NaN entries are ignored."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr) & (arr + pseudo > 0)]
    return float(np.median(np.log2(arr + pseudo))) if len(arr) else float("nan")


def read_bedpe(path: str | Path) -> pd.DataFrame:
    """Juicer bedpe (loops or contact domains); header and comment lines start with '#'. Adds 'chr' when missing."""
    opener = gzip.open if str(path).endswith(".gz") else open
    rows = []
    with opener(path, "rt") as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            f = line.rstrip("\n").split("\t")
            rows.append((f[0], int(f[1]), int(f[2]), f[3], int(f[4]), int(f[5])))
    table = pd.DataFrame(rows, columns=["chrom1", "x1", "x2", "chrom2", "y1", "y2"])
    for c in ("chrom1", "chrom2"):
        table[c] = np.where(table[c].str.startswith("chr"), table[c], "chr" + table[c])
    return table


def domain_edges_between(domains: pd.DataFrame, chrom: str, a: int, b: int) -> int:
    """Number of distinct called domain edges (x1 or x2 of a domain) strictly between positions a and b."""
    lo, hi = min(a, b), max(a, b)
    sub = domains.loc[domains.chrom1 == chrom]
    edges = np.unique(np.r_[sub.x1.to_numpy(), sub.x2.to_numpy()])
    return int(((edges > lo) & (edges < hi)).sum())


def same_domain(domains: pd.DataFrame, chrom: str, a: int, b: int) -> bool:
    """True if one called domain [x1, x2) contains both positions."""
    lo, hi = min(a, b), max(a, b)
    sub = domains.loc[domains.chrom1 == chrom]
    return bool(((sub.x1 <= lo) & (sub.x2 > hi)).any())


def loop_anchors(loops: pd.DataFrame, chrom: str, start: int, end: int) -> int:
    """Number of loops with at least one anchor overlapping [start, end)."""
    sub = loops.loc[loops.chrom1 == chrom]
    left = (sub.x1 < end) & (sub.x2 > start)
    right = (sub.y1 < end) & (sub.y2 > start)
    return int((left | right).sum())


def motif_points_toward(motif_strand: str, site: int, target: int) -> str:
    """Direction a CTCF motif points in the convergent-loop convention (MA0139 on + points to higher coordinates):
    'target' if it points toward the target position, else 'away'."""
    points_right = motif_strand == "+"
    return "target" if points_right == (target > site) else "away"


def relative_strand(motif_strand: str, other_strand: str) -> str:
    """'same' or 'opposite' strand relative to a gene's transcription or a protospacer."""
    return "same" if motif_strand == other_strand else "opposite"
