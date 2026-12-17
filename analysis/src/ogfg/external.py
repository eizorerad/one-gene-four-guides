"""The measurement law in another laboratory's data (protocol external-replication-v1).

The criterion is the frozen one: `same`, `other` and E of `alt_representation.part1_measure`, generalised from four
guides to G; the closed-form signal-to-noise prediction of notebook 01.5; the control-pool gate; and the verdict rules
of the protocol's §9, coded here so that the runner and the notebook read one definition.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, stats

SEED = 20260908
N_MAIN, N_REF, REPEATS = 120, 60, 100
THRESHOLD = 0.75
OUR_POOL = 5060                    # our smallest control pool (5,066 / 5,062 / 5,060)
POOL_TOLERANCE = 0.015             # the project's precision tolerance (rule V2*)
PATHWAY_INDEX = {"IFNB": 0, "IFNG": 1, "INS": 2, "TGFB": 3, "TNFA": 4}


# ---------------------------------------------------------------------------------------------- control-pool gate
def pool_sizes(n: int) -> list[int]:
    """Calibration / construction / evaluation sizes for one control guide of n cells (`np.array_split` into 3)."""
    return [len(part) for part in np.array_split(np.arange(n), 3)]


def smallest_pool(guide_counts) -> int:
    """Smallest of the three pools over all control guides of a stratum."""
    return int(np.array([pool_sizes(int(n)) for n in guide_counts]).sum(axis=0).min())


def predicted_same(signal2, noise_build, noise_ref):
    """Notebook 01.5's closed form: 1 - s^2 / sqrt((s^2 + nb)(s^2 + nr))."""
    signal2 = np.asarray(signal2, dtype=float)
    return 1 - signal2 / np.sqrt((signal2 + noise_build) * (signal2 + noise_ref))


def inflation(pool: float, ours: float = OUR_POOL, threshold: float = THRESHOLD) -> float:
    """Rise of `same` at the threshold when our pools (size `ours`) are replaced by pools of size `pool`.

    Equal per-cell noise in controls and guide cells; noise in units of the per-cell trace."""
    def at(x, n):
        return float(predicted_same(x, 1 / N_MAIN + 1 / n, 1 / N_REF + 1 / n))
    signal = optimize.brentq(lambda x: at(x, ours) - threshold, 1e-12, 10.0, xtol=1e-15)
    return at(signal, pool) - threshold


def minimum_pool(tolerance: float = POOL_TOLERANCE, ours: float = OUR_POOL) -> float:
    """Pool size at which `inflation` equals the tolerance (831.39 for the protocol's values)."""
    return optimize.brentq(lambda n: inflation(n, ours) - tolerance, 50.0, ours, xtol=1e-9)


POOL_MIN = int(np.ceil(minimum_pool()))   # 832


# ---------------------------------------------------------------------------------------------- the criterion
def gene_number(pathway: str, target: str, pathway_targets) -> int:
    """Seed index: 100 x pathway index + the target's index among the sorted non-NT targets of the pathway object."""
    ordered = sorted(t for t in set(pathway_targets) if t != "NT")
    if len(ordered) >= 100:
        raise ValueError("A pathway object with 100 or more targets would collide with the next pathway's seeds.")
    return 100 * PATHWAY_INDEX[pathway] + ordered.index(target)


def part1_measure(d: dict, gene_number: int, n_main: int = N_MAIN, n_ref: int = N_REF, repeats: int = REPEATS,
                  seed: int = SEED) -> dict:
    """`alt_representation.part1_measure` for any number of guides G >= 2, with the per-guide `same`.

    Per repeat: per guide a permutation by SeedSequence([seed, gene_number, repeat, guide]); the first n_ref cells give
    the reference mean minus the evaluation-control mean, the next n_main the build mean minus the construction-control
    mean. `same` averages the G diagonal distances, `other` the G(G - 1) ordered off-diagonal ones."""
    groups = d["groups"]
    G = len(groups)
    if G < 2:
        raise ValueError("At least two guides are required.")
    off = ~np.eye(G, dtype=bool)
    same_r, other_r, diag = [], [], []
    for repeat in range(repeats):
        builds, refs = [], []
        for i, g in enumerate(groups):
            order = np.random.default_rng(np.random.SeedSequence([seed, gene_number, repeat, i])).permutation(len(g))
            refs.append(g[order[:n_ref]].mean(axis=0) - d["eval"])
            builds.append(g[order[n_ref:][:n_main]].mean(axis=0) - d["build"])
        a, b = np.vstack(builds), np.vstack(refs)
        norm = np.linalg.norm(a, axis=1)[:, None] * np.linalg.norm(b, axis=1)[None, :]
        distance = 1 - np.clip(np.divide(a @ b.T, norm, out=np.full(norm.shape, np.nan), where=norm > 0), -1, 1)
        same_r.append(np.diagonal(distance).mean())
        other_r.append(distance[off].mean())
        diag.append(np.diagonal(distance).copy())
    same, other = float(np.mean(same_r)), float(np.mean(other_r))
    return dict(same=same, other=other, E=other - same, same_guides=np.vstack(diag).mean(axis=0),
                same_repeats=np.array(same_r), other_repeats=np.array(other_r), pairs=int(off.sum()))


def closed_form(groups, build: np.ndarray, z_construction: np.ndarray, z_evaluation: np.ndarray,
                calibration_trace: float | None = None, n_main: int = N_MAIN, n_ref: int = N_REF) -> pd.DataFrame:
    """Notebook 01.5's signal/noise decomposition per guide (variances with ddof = 1, summed over features)."""
    var_con = np.asarray(z_construction, dtype=np.float64).var(axis=0, ddof=1).sum() / len(z_construction)
    var_eva = np.asarray(z_evaluation, dtype=np.float64).var(axis=0, ddof=1).sum() / len(z_evaluation)
    rows = []
    for i, cells in enumerate(groups):
        cells = np.asarray(cells, dtype=np.float64)
        observed = cells.mean(axis=0) - build
        trace = cells.var(axis=0, ddof=1).sum()
        noise_all = trace / len(cells) + var_con
        signal2 = max(float((observed ** 2).sum()) - noise_all, 0.0)
        noise_build = trace / n_main + var_con
        noise_ref = trace / n_ref + var_eva
        rows.append(dict(guide_index=i, cells=len(cells), raw_norm=float(np.linalg.norm(observed)),
                         signal=float(np.sqrt(signal2)), noise_N120=float(np.sqrt(noise_build)),
                         noise_ref60=float(np.sqrt(noise_ref)), guide_trace=float(trace),
                         variance_inflation=float(trace / calibration_trace) if calibration_trace else np.nan,
                         same_predicted=float(predicted_same(signal2, noise_build, noise_ref))))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- verdict rules (§9)
def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for k of n (descriptive)."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (float(centre - half), float(centre + half))


def test1(same_units, threshold: float = THRESHOLD, min_units: int = 10, all_units: int | None = None) -> dict:
    """Test 1 (§9.1): reproduced if more than half of the available units have `same` > threshold.

    An undefined value makes the test unavailable (never dropped). `all_units` (available + unavailable units of the
    admitted strata) gives the descriptive worst-case bounds."""
    values = np.asarray(pd.Series(same_units, dtype=float), dtype=float)
    n, k = len(values), int((values > threshold).sum())
    low, high = wilson(k, n)
    out = dict(units=n, above=k, fraction=k / n if n else np.nan, wilson_low=low, wilson_high=high,
               undefined=int((~np.isfinite(values)).sum()))
    if all_units is not None:
        out.update(all_units=int(all_units), bound_low=k / all_units, bound_high=(k + all_units - n) / all_units)
    if n < min_units or out["undefined"]:
        return dict(out, verdict="unavailable")
    return dict(out, verdict="reproduced" if k / n > 0.5 else "not reproduced")


def test2(predicted, observed, min_guides: int = 30, min_spread: float = 0.10) -> dict:
    """Test 2 (§9.2), the ordered rule: undefined -> unavailable; MAD > 0.08 -> not reproduced; r not assessable ->
    calibration only (MAD <= 0.05) or partial; r undefined or < 0.90 -> not reproduced; MAD <= 0.05 and r >= 0.95 ->
    reproduced; otherwise partial."""
    p = np.asarray(predicted, dtype=float)
    o = np.asarray(observed, dtype=float)
    n = len(p)
    undefined = int((~np.isfinite(p) | ~np.isfinite(o)).sum())
    out = dict(guides=n, undefined=undefined)
    if n == 0 or undefined:
        return dict(out, r=np.nan, mad=np.nan, signed_error=np.nan, largest_error=np.nan, sd_predicted=np.nan,
                    r_assessable=False, verdict="unavailable")
    error = p - o
    mad = float(np.abs(error).mean())
    spread = float(p.std(ddof=1)) if n > 1 else np.nan
    assessable = bool(n >= min_guides and spread >= min_spread)
    r = float(np.corrcoef(p, o)[0, 1]) if n > 2 and p.std() > 0 and o.std() > 0 else np.nan
    out.update(r=r, mad=mad, signed_error=float(error.mean()), largest_error=float(np.abs(error).max()),
               sd_predicted=spread, r_assessable=assessable)
    if mad > 0.08:
        verdict = "not reproduced"
    elif not assessable:
        verdict = "calibration only" if mad <= 0.05 else "partial"
    elif not np.isfinite(r) or r < 0.90:
        verdict = "not reproduced"
    elif mad <= 0.05 and r >= 0.95:
        verdict = "reproduced"
    else:
        verdict = "partial"
    return dict(out, verdict=verdict)


def read_pair(primary: str, adjusted: str) -> str:
    """Component outcome of one test: agreement gives the outcome, disagreement 'depth-sensitive'."""
    return primary if primary == adjusted else f"depth-sensitive (primary {primary}, adjusted {adjusted})"


def law_in_variant(test1_outcome: str, test2_outcome: str) -> str:
    """Within one variant: holds (both reproduced), fails (at least one not reproduced) or neither."""
    if test1_outcome == "reproduced" and test2_outcome == "reproduced":
        return "holds"
    if "not reproduced" in (test1_outcome, test2_outcome):
        return "fails"
    return "neither"


def law_verdict(primary: tuple[str, str], adjusted: tuple[str, str]) -> str:
    """Protocol §9.3: the joint verdict is formed per variant first, then read across the pair."""
    lp, la = law_in_variant(*primary), law_in_variant(*adjusted)
    def failed(pair):
        return [name for name, o in zip(("Test 1", "Test 2"), pair) if o == "not reproduced"]
    if lp == la == "holds":
        return "reproduces"
    if lp == la == "fails":
        fp, fa = failed(primary), failed(adjusted)
        if fp == fa:
            return "fails to reproduce (" + " and ".join(fp) + ")"
        return ("fails to reproduce: the joint claim is not reproduced in either variant; the failed component depends "
                f"on depth (primary {' and '.join(fp)}, adjusted {' and '.join(fa)})")
    if {lp, la} == {"holds", "fails"}:
        return f"depth-sensitive (primary {lp}, adjusted {la})"
    return (f"neither (primary: Test 1 {primary[0]}, Test 2 {primary[1]}; "
            f"adjusted: Test 1 {adjusted[0]}, Test 2 {adjusted[1]})")


def knockdown_vs_control(guide: np.ndarray, control: np.ndarray, n_boot: int, rng, floor: float = -8.0) -> dict:
    """`guide_context.knockdown_bootstrap` with the same draws, plus `se_total`: the SD of the bootstrap log2 ratios
    that resample both the guide and the control cells (the SE for a comparison against zero knockdown)."""
    baseline = control.mean()
    guide_means = guide[rng.integers(0, len(guide), size=(n_boot, len(guide)))].mean(axis=1)
    control_means = control[rng.integers(0, len(control), size=(n_boot, len(control)))].mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_guide = np.maximum(np.log2(guide_means / baseline), floor)
        log_total = np.maximum(np.log2(guide_means / control_means), floor)
    estimate = float(np.log2(guide.mean() / baseline)) if guide.mean() > 0 else floor
    return {"log2": estimate, "ci_low": float(np.percentile(log_total, 2.5)),
            "ci_high": float(np.percentile(log_total, 97.5)), "se_guide": float(log_guide.std(ddof=1)),
            "se_total": float(log_total.std(ddof=1))}


def duplicate_cells(names, guides, replicate, column_hashes) -> dict:
    """Protocol §5: no physical cell counted twice. Identical count vectors, and same-guide barcode collisions."""
    names = pd.Series(np.asarray(names, dtype=str))
    hashes = pd.Series(np.asarray(column_hashes))
    identical = int(hashes.duplicated(keep=False).sum())
    fields = names.str.split("_")
    out = dict(identical_count_vectors=identical)
    if not (fields.str.len() >= 3).all():
        return dict(out, barcode_check="not assessable", passed=identical == 0)
    frame = pd.DataFrame(dict(barcode=fields.str[:3].str.join("_"), guide=np.asarray(guides, dtype=str),
                              replicate=np.asarray(replicate, dtype=str)))
    pairs = same = 0
    for _, group in frame.groupby(["replicate", "barcode"]):
        if len(group) < 2:
            continue
        counts = group.guide.value_counts()
        pairs += len(group) * (len(group) - 1) // 2
        same += int((counts * (counts - 1) // 2).sum())
    share = same / pairs if pairs else np.nan
    ok = identical == 0 and (pairs < 10 or share < 0.5)
    return dict(out, barcode_check="assessed", collision_pairs=int(pairs), same_guide_pairs=int(same),
                same_guide_share=float(share) if pairs else None, passed=bool(ok))


def spearman(x, y) -> float:
    frame = pd.DataFrame(dict(x=x, y=y)).dropna()
    if len(frame) < 3 or frame.x.nunique() < 2 or frame.y.nunique() < 2:
        return np.nan
    return float(stats.spearmanr(frame.x, frame.y).statistic)
