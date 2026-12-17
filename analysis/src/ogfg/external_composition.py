"""Bookkeeping and frozen descriptive screens for external-composition-v1.

No function here identifies target-specific composition separately from stimulus.
"""
from pathlib import Path

import numpy as np
import pandas as pd

NAMED = {
    "IFNB": ("INTERFERON_ALPHA_RESPONSE", "INTERFERON_GAMMA_RESPONSE"),
    "IFNG": ("INTERFERON_ALPHA_RESPONSE", "INTERFERON_GAMMA_RESPONSE"),
    "INS": ("PI3K_AKT_MTOR_SIGNALING", "MTORC1_SIGNALING"),
    "TGFB": ("TGF_BETA_SIGNALING",),
    "TNFA": ("TNFA_SIGNALING_VIA_NFKB", "INFLAMMATORY_RESPONSE"),
}
BIOLOGICAL_READING = "uninterpretable with respect to stimulus"
KEYS = ["line", "pathway", "target", "variant"]


def expanded_units(table):
    """Give historical variant-less unavailable rows both explicit variant labels."""
    missing = table.loc[~table.available]
    assert missing.variant.isna().all()
    result = pd.concat([table.loc[table.available], missing.assign(variant="primary"),
                        missing.assign(variant="depth-adjusted")], ignore_index=True)
    assert not result.duplicated(KEYS).any()
    return result


def load_cache(path):
    with np.load(Path(path), allow_pickle=False) as arrays:
        d = {k: arrays[k].copy() for k in ("cal", "build", "eval", "names")}
        d.update(target=str(arrays["target"]), target_index=int(arrays["target_index"]),
                 ids=arrays["ids"].tolist(),
                 groups=[arrays[f"group{i}"].copy() for i in range(3)],
                 cells=[arrays[f"cells{i}"].copy() for i in range(3)])
    return d


def without_named(d, pathway):
    named = {"HALLMARK_" + name for name in NAMED[pathway]}
    missing = sorted(named - set(d["names"]))
    keep = ~np.isin(d["names"], sorted(named))
    out = dict(d, names=d["names"][keep], groups=[g[:, keep] for g in d["groups"]])
    out.update({key: d[key][keep] for key in ("cal", "build", "eval")})
    return out, dict(named_programmes="|".join(sorted(named)),
                     removed_programmes="|".join(sorted(named & set(d["names"]))),
                     missing_named_programmes="|".join(missing), named_complete=not missing)


def unit_screen(comparison, simulations, splits=20, datasets=250):
    """Protocol §3. Missing splits/datasets never become screen negatives."""
    group = comparison.loc[comparison.scenario == "original_norms"]
    sims = simulations.loc[simulations.scenario == "original_norms"]
    counts = sims.groupby("split").simulation.nunique()
    complete = (len(group) == splits and set(group.split) == set(range(splits))
                and group.status.eq("available").all() and len(counts) == splits
                and counts.eq(datasets).all()
                and np.isfinite(group[["observed_E", "observed_same", "same_gap", "E_q95"]]).all().all())
    out = dict(screen_available=bool(complete), beyond_yardstick=False, screen_state="unavailable",
               available_splits=int(group.status.eq("available").sum()),
               practical_pass=False, envelope_pass=False, precision_match=False, angular_resolved=False,
               envelope=np.nan, above_envelope=0, above_own_range=0, observed_E_min=np.nan,
               observed_same_median=np.nan, same_gap_median=np.nan)
    if len(group):
        valid = group.loc[group.status.eq("available")]
        out["above_own_range"] = int((valid.observed_E > valid.E_q95).sum())
    if not complete:
        return out
    envelope = float(group.E_q95.max())
    practical = bool((group.observed_E > .10).all())
    exceed = int((group.observed_E > envelope).sum())
    gap = float(group.same_gap.median())
    same = float(group.observed_same.median())
    match, resolved = abs(gap) < .015, same <= .75
    passed = practical and exceed == splits and match and resolved
    return dict(out, beyond_yardstick=passed,
                screen_state="beyond_yardstick" if passed else "unresolved" if not resolved else "not established",
                practical_pass=practical, envelope_pass=exceed == splits, precision_match=match,
                angular_resolved=resolved, envelope=envelope, above_envelope=exceed,
                observed_E_min=float(group.observed_E.min()), observed_same_median=same,
                same_gap_median=gap)


def panel_summaries(units):
    """Denominators include every coverage-eligible unit, even unavailable models."""
    rows = []
    for keys, group in units.groupby(["line", "variant", "representation"], sort=True):
        eligible = group.loc[group.available]
        n = len(eligible)
        passed = eligible.loc[eligible.beyond_yardstick]
        unavailable = int((~eligible.screen_available).sum())
        positive = n >= 10 and 5 * len(passed) >= n and passed.target.nunique() >= 5
        state = ("passes conditional numerical screen" if positive else
                 "unavailable" if n < 10 or unavailable else "not established")
        rows.append(dict(zip(["line", "variant", "representation"], keys), all_units=len(group),
                         eligible=n, unavailable_models=unavailable, numerical_passes=len(passed),
                         passing_genes=passed.target.nunique(), fraction_low=len(passed)/n if n else np.nan,
                         fraction_high=(len(passed)+unavailable)/n if n else np.nan,
                         panel_state=state, biological_reading=BIOLOGICAL_READING))
    return pd.DataFrame(rows)
