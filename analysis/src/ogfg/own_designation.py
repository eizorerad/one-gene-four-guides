"""Frozen half-sample designation diagnostic; no transfer or envelope estimate."""
import hashlib
import json

import numpy as np
import pandas as pd

LABELS = ("g1", "g2", "g3", "g4")
CONTROL_ROLES = ("construction", "evaluation")


def membership_digest(identities):
    """SHA256 of UTF-8 compact JSON string array, in the actual selected order."""
    return hashlib.sha256(json.dumps(list(map(str, identities)), ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def split_indices(rows, entropy):
    rows = np.asarray(rows, dtype=np.int64)
    order = np.random.default_rng(np.random.SeedSequence(entropy)).permutation(rows)
    n = len(order) // 2
    return order[:n], order[n:2 * n], order[2 * n:]


def partition(payload, capture_code, outer, seed=20260908):
    """Return disjoint, equally sized guide/control halves and identity receipts.

    Controls split within each original control guide. The same receipt and
    row indices serve both representations; calibration is never partitioned.
    """
    halves, guide_records, control_records = {}, [], []
    for g in range(4):
        prefix = f"g{g}"
        halves[prefix] = split_indices(np.arange(len(payload[prefix + "_z"])),
                                      [seed, 9401, capture_code, int(payload["target_index"]), outer, g])
        for half, rows in zip(("A", "B", "unused"), halves[prefix]):
            cells = payload[prefix + "_cells"][rows]
            guide_records.append(dict(outer=outer, group=prefix, guide_index=g,
                Guide=str(payload["guide_ids"][g]), half=half, cells=len(rows),
                sha256=membership_digest(cells), unused_cell=str(cells[0]) if half == "unused" and len(cells) else ""))
    for role_index, role in enumerate(CONTROL_ROLES):
        identities = payload[role + "_control_guides"]
        pieces = [[], [], []]
        for g, guide in enumerate(sorted(set(identities))):
            split = split_indices(np.flatnonzero(identities == guide),
                                  [seed, 9402, capture_code, outer, role_index, g])
            for h, (half, rows) in enumerate(zip(("A", "B", "unused"), split)):
                pieces[h].extend(rows)
                cells = payload[role + "_cells"][rows]
                control_records.append(dict(outer=outer, group=role, guide_index=g, Guide=str(guide),
                    half=half, cells=len(rows), sha256=membership_digest(cells),
                    unused_cell=str(cells[0]) if half == "unused" and len(cells) else ""))
        halves[role] = tuple(np.asarray(rows, dtype=np.int64) for rows in pieces)
    return halves, guide_records, control_records


def candidate_statistics(scores, membership, target_index, half, seed=20260908,
                         splits=20, fit_fraction=0.4):
    """Ratio of split medians, retaining all four candidates and control sign."""
    groups = [scores[f"g{g}"][membership[f"g{g}"][half]] for g in range(4)]
    if any(len(x) - int(np.floor(fit_fraction * len(x))) < 2 for x in groups):
        return np.full(4, np.nan), np.full(4, np.nan), np.full(4, np.nan), "fewer than two assessment rows"
    build = scores["construction"][membership["construction"][half]].mean(axis=0)
    evaluation = scores["evaluation"][membership["evaluation"][half]].mean(axis=0)
    pair_values = np.empty((splits, 4, 4))
    for split in range(splits):
        means = []
        for g, group in enumerate(groups):
            entropy = ([seed, 5001, target_index, g] if split == 0 else
                       [seed, 6001, target_index, split, g])
            order = np.random.default_rng(np.random.SeedSequence(entropy)).permutation(len(group))
            means.append(group[order[int(np.floor(fit_fraction * len(group))):]].mean(axis=0))
        means = np.asarray(means)
        # Axis 0 = held out; axis 1 = source. Diagonal never enters a ratio.
        delta = means[None, :, :] - means[:, None, :] - build + evaluation
        pair_values[split] = np.mean(delta ** 2, axis=2)
    return ratios_from_pairs(pair_values)


def ratios_from_pairs(pair_values):
    yes, no = [], []
    for g in range(4):
        incident = [(h, s) for h in range(4) for s in range(4) if h != s and g in (h, s)]
        other = [(h, s) for h in range(4) for s in range(4) if h != s and g not in (h, s)]
        yes.append(np.median(np.mean([pair_values[:, h, s] for h, s in incident], axis=0)))
        no.append(np.median(np.mean([pair_values[:, h, s] for h, s in other], axis=0)))
    yes, no = np.asarray(yes), np.asarray(no)
    ratio = np.divide(yes, no, out=np.full(4, np.nan), where=no > 0)
    return ratio, yes, no, "" if np.isfinite(ratio).all() else "zero denominator or nonfinite candidate ratio"


def designate(ratios, reason=""):
    if reason or not np.isfinite(ratios).all():
        return -1, False, reason or "nonfinite candidate ratio"
    tied = np.count_nonzero(ratios == np.max(ratios)) > 1
    return (-1, True, "exact maximal tie") if tied else (int(np.argmax(ratios)), False, "")


def binary_equivalent(disagreement):
    if not np.isfinite(disagreement) or not 0 <= disagreement <= 0.5:
        return np.nan
    return float((1 - np.sqrt(1 - 2 * disagreement)) / 2)


def outer_record(outer, ratios, winners, ties, reasons, threshold=4.0):
    a, b = winners
    comparable = a >= 0 and b >= 0
    apparent = [float(ratios[h][g]) if g >= 0 else np.nan for h, g in enumerate(winners)]
    cross = [float(ratios[1][a]), float(ratios[0][b])] if comparable else [np.nan, np.nan]
    return dict(outer=outer, available=comparable,
        winner_A=LABELS[a] if a >= 0 else "unavailable", winner_B=LABELS[b] if b >= 0 else "unavailable",
        tied_A=ties[0], tied_B=ties[1], reason_A=reasons[0], reason_B=reasons[1],
        apparent_A=apparent[0], apparent_B=apparent[1],
        heldout_B_of_A=cross[0], heldout_A_of_B=cross[1],
        # Match the measurement half: A's maximum versus A's value selected by B.
        optimism_A=apparent[0] - cross[1], optimism_B=apparent[1] - cross[0],
        apparent_pair_median=float(np.median(apparent)) if comparable else np.nan,
        cross_pair_median=float(np.median(cross)) if comparable else np.nan,
        cross_call=bool(np.median(cross) > threshold) if comparable else None,
        apparent_call=bool(np.median(apparent) > threshold) if comparable else None,
        label_disagree=bool(a != b) if comparable else None,
        call_disagree=bool((apparent[0] > threshold) != (apparent[1] > threshold)) if comparable else None)


def target_summary(partitions, original_ratio, original_guide, threshold=4.0):
    valid = partitions.loc[partitions.available]
    app = valid[["apparent_A", "apparent_B"]].to_numpy().ravel()
    cross = valid[["heldout_A_of_B", "heldout_B_of_A"]].to_numpy().ravel()
    delta = app - cross
    def statistic(values, method):
        return float(getattr(np, method)(values)) if len(values) else np.nan
    d_label = float(valid.label_disagree.astype(bool).mean()) if len(valid) else np.nan
    d_call = float(valid.call_disagree.astype(bool).mean()) if len(valid) else np.nan
    return dict(original_ratio=float(original_ratio), original_guide=original_guide,
        partitions=len(partitions), comparable=len(valid), unavailable=len(partitions) - len(valid),
        tied_A=int(partitions.tied_A.sum()), tied_B=int(partitions.tied_B.sum()),
        unavailable_A=int(partitions.winner_A.eq("unavailable").sum()),
        unavailable_B=int(partitions.winner_B.eq("unavailable").sum()),
        apparent_median=statistic(app, "median"), cross_median=statistic(cross, "median"),
        optimism_median=statistic(delta, "median"), optimism_mean=statistic(delta, "mean"),
        optimism_min=statistic(delta, "min"), optimism_max=statistic(delta, "max"),
        apparent_gt4_fraction=float(np.mean(app > threshold)) if len(app) else np.nan,
        cross_gt4_fraction=float(np.mean(cross > threshold)) if len(cross) else np.nan,
        cross_pair_gt4_fraction=float(valid.cross_call.astype(bool).mean()) if len(valid) else np.nan,
        label_disagreement=d_label, label_p_binary=binary_equivalent(d_label),
        call_disagreement=d_call, call_p_binary=binary_equivalent(d_call),
        actual_guide_error_available=False, noise_fraction_available=False)


def panel_summary(partitions, outer_partitions, panel_size=16, minimum=4):
    rows = []
    for (capture, variant), lane in partitions.groupby(["capture", "variant"], sort=False):
        for outer in range(outer_partitions):
            group = lane.loc[lane.outer == outer]
            valid = group.loc[group.available]
            missing = panel_size - len(valid)
            cross = int(valid.cross_call.astype(bool).sum())
            apparent = int(valid.apparent_call.astype(bool).sum())
            rows.append(dict(capture=capture, variant=variant, outer=outer, denominator=panel_size,
                comparable=len(valid), unavailable=missing, cross_lower=cross, cross_upper=cross + missing,
                apparent_lower=apparent, apparent_upper=apparent + missing,
                cross_often_lower=cross >= minimum, cross_often_upper=cross + missing >= minimum,
                apparent_often_lower=apparent >= minimum, apparent_often_upper=apparent + missing >= minimum))
    return pd.DataFrame(rows)
