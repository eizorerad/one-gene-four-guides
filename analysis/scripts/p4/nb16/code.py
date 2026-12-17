# %% [setup]
from pathlib import Path
from datetime import datetime, timezone
import importlib.metadata
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

from ogfg import p4_c2_statistic as st
from ogfg.run_record import verify_manifest

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "config/cohort.yml").exists())
RUNS = ROOT / "results/runs"
ADMISSION = RUNS / "20261029T062108Z_p4_c2_admission_collect"
REAL = RUNS / "20261029T070018Z_p4_c2_real"
ENVELOPE = RUNS / "20261029T122138Z_p4_c2_envelope_collect"
DECISION = ROOT / "docs/decisions/207-c2-frozen.md"
PROTOCOL = ROOT / "docs/protocol/p4-c2-own-direction-v4.md"
for run in (ADMISSION, REAL, ENVELOPE):
    verify_manifest(run / "manifest.json")
ALPHA, S2_FAIL_AT = 0.05, 130 / 2000
TIER_COLORS = {1: "#2a78d6", 2: "#eb6834"}
INK, REFERENCE = "#111111", "#878781"
plt.style.use("default")
plt.rcParams.update({"figure.dpi": 110, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
pd.set_option("display.max_columns", 30)
pd.set_option("display.precision", 4)
real_manifest = json.loads((REAL / "manifest.json").read_text())
assert real_manifest["parameters"]["protocol_sha256"] in DECISION.read_text()
# %% [noiseless]
P, G = 12, 3


def unit(rng):
    v = rng.normal(size=P)
    return v / np.linalg.norm(v)


def panel(rng, amps, own=None, varying=0.0, recurrent=False, n_genes=20, n_strata=6):
    genes = []
    for _ in range(n_genes):
        v0 = unit(rng)
        blocks = []
        for _ in range(n_strata):
            v = v0 if recurrent else unit(rng)
            a = np.asarray(amps, float) * (1 + varying * rng.normal(size=G))
            X = np.outer(a, v) * np.sqrt(P)
            if own is not None:
                X[own] += 0.25 * np.sqrt(P) * v0[::-1]
            blocks.append(X)
        genes.append(np.stack(blocks))
    return genes


def value(genes, lam, vproj):
    return float(st.soft_recurrence_settings(genes, [{"lam": lam}], k=0, vproj=vproj)[0][0])


cases = {
    "(av, av + r, av): one-guide addition at equal strengths": dict(amps=[1, 1, 1], own=1, recurrent=True),
    "strength only, unequal strengths": dict(amps=[0.6, 1.0, 1.4]),
    "strength only, stratum-varying ratios, recurrent direction": dict(amps=[0.8, 1.0, 1.2], varying=0.3, recurrent=True),
}
noiseless = pd.DataFrame([dict(case=name, frozen_statistic=value(panel(np.random.default_rng(11), **kw), 1e-5, "profile"),
                               hard_projection=value(panel(np.random.default_rng(11), **kw), 0.0, "profile"),
                               without_own_direction_removal=value(panel(np.random.default_rng(11), **kw), 1e-5, False))
                          for name, kw in cases.items()]).set_index("case")
display(noiseless)
# %% [admission]
admission = json.loads((ADMISSION / "admission.json").read_text())
rows = pd.read_csv(ADMISSION / "rows.csv")
size = rows[(rows.kind == "size") & (rows.representation == "depth")].copy()
size["status"] = np.where(size.s2_pass, "passes", "exceeds nominal")
display(pd.Series({"admitted": admission["admitted"], "reading": admission["reading"],
                   "tier-1 rows failing": len(admission["tier1_failures"]),
                   "tier-2 rows failing": len(admission["tier2_failures"])}, name="admission").to_frame())
display(size[["row", "tier", "panels", "rejections", "rate", "ci_low", "ci_high", "status"]].reset_index(drop=True))
# %% [size_figure]
fig_size, ax = plt.subplots(figsize=(7.0, 6.2))
order = size.sort_values(["tier", "rate"]).reset_index(drop=True)
for i, r in order.iterrows():
    color = TIER_COLORS[int(r.tier)]
    ax.plot([r.ci_low, r.ci_high], [i, i], color=color, lw=2, solid_capstyle="round")
    ax.plot(r.rate, i, "o", color=color, ms=6, mec="white", mew=1.5)
ax.axvline(ALPHA, color=REFERENCE, lw=1, ls="--")
ax.axvline(S2_FAIL_AT, color=INK, lw=1, ls=":")
ax.set_yticks(range(len(order)), order.row, fontsize=7)
ax.set_xlabel("rejection rate at p <= 0.05 (2,000 planted panels, 95% interval)")
ax.text(ALPHA, len(order) - 0.3, "nominal 0.05 ", color=REFERENCE, fontsize=7, va="bottom", ha="right")
ax.text(S2_FAIL_AT, len(order) - 0.3, " gate fails a row at 130/2,000", color=INK, fontsize=7, va="bottom", ha="left")
handles = [plt.Line2D([], [], color=TIER_COLORS[t], marker="o", lw=2, label=lab)
           for t, lab in ((1, "tier 1: strength-only null (gating)"), (2, "tier 2: wider null (measured)"))]
ax.legend(handles=handles, loc="center right", frameon=False, fontsize=7)
ax.set_title("C2 admission: size in every mandatory scenario (deciding, depth-adjusted)", fontsize=9)
fig_size.tight_layout()
plt.show()
# %% [power]
power = rows[(rows.kind == "power") & (rows.representation == "depth")][["row", "panels", "rejections", "rate", "ci_low", "ci_high"]]
display(power.reset_index(drop=True))
fig_power, ax = plt.subplots(figsize=(5.4, 3.4))
curve = power[power.row.isin(["power_equal_0.15", "power_benchmark_equal_0.25", "power_equal_0.40"])].copy()
curve["effect"] = [0.15 if "0.15" in r else 0.40 if "0.40" in r else 0.25 for r in curve.row]
curve = curve.sort_values("effect")
ax.plot(curve.effect, curve.rate, color=TIER_COLORS[1], lw=2, marker="o", ms=6, mec="white", mew=1.5)
ax.vlines(curve.effect, curve.ci_low, curve.ci_high, color=TIER_COLORS[1], lw=2)
ax.axhline(0.50, color=REFERENCE, lw=1, ls="--")
ax.text(0.405, 0.51, "frozen floor for the lower bound", color=REFERENCE, fontsize=7, ha="right", va="bottom")
ax.set_xlabel("one-guide addition (x guide-mean noise norm; equal strengths, 25% of genes)", fontsize=8)
ax.set_ylabel("panel power (deciding)")
ax.set_ylim(0, 1.02)
ax.set_title("C2 power curve on planted data", fontsize=9)
fig_power.tight_layout()
plt.show()
# %% [real]
real = json.loads((REAL / "result.json").read_text())
main = pd.DataFrame({k: real[k] for k in ("decision", "primary")}).T[["T", "p", "exceedances", "B", "rank", "rank_at_cap"]]
main["p_mc_low"] = [real[k]["p_mc_interval"][0] for k in ("decision", "primary")]
main["p_mc_high"] = [real[k]["p_mc_interval"][1] for k in ("decision", "primary")]
display(main)
display(pd.Series({"reading": real["reading"], "equal-weight p (B = 199)": real["equal_weight"]["p"]}, name="real data").to_frame())
null = np.load(REAL / "decision_null.npy")
fig_null, ax = plt.subplots(figsize=(5.4, 3.2))
ax.hist(1000 * null, bins=60, color=REFERENCE, edgecolor="white", linewidth=0.5)
ax.axvline(1000 * real["decision"]["T"], color=INK, lw=2)
ax.text(1000 * real["decision"]["T"], ax.get_ylim()[1] * 0.92, f"observed T, p = {real['decision']['p']:.4f} ",
        fontsize=7, ha="right")
ax.set_xlabel("T x 1,000 under the fitted composite reference (4,999 draws)")
ax.set_ylabel("draws")
ax.set_title("C2 on the real data (depth-adjusted, deciding)", fontsize=9)
fig_null.tight_layout()
plt.show()
# %% [diagnostics]
leave = pd.read_csv(REAL / "leave_out.csv")
contrib = pd.read_csv(REAL / "per_gene_contributions.csv")
stability = pd.read_csv(REAL / "selection_stability.csv")
summary_leave = leave.groupby("left_out").agg(units=("p", "size"), p_min=("p", "min"), p_max=("p", "max"),
                                              p_above_005=("p", lambda p: int((p > ALPHA).sum())))
display(summary_leave)
display(leave[leave.left_out.isin(["line", "pathway"])][["left_out", "unit", "T", "p", "rank"]].reset_index(drop=True))
total = contrib.contribution.sum()
ten = contrib.contribution.nlargest(10).sum()
derived = pd.Series({"genes": len(contrib), "positive_contributions": int((contrib.contribution > 0).sum()),
                     "ten_largest_share_of_net_T": ten / total,
                     "ten_largest_share_of_positive_contributions": ten / contrib.contribution[contrib.contribution > 0].sum(),
                     "tier1_rows": int((size.tier == 1).sum()), "tier2_rows": int((size.tier == 2).sum()),
                     "tier2_rows_failing": len(admission["tier2_failures"]),
                     "tier1_largest_upper_bound": size[size.tier == 1].ci_high.max()}, name="value")
display(derived.to_frame())
display(stability.groupby("rank").T.agg(["size", "min", "max"]))
fig_leave, ax = plt.subplots(figsize=(5.8, 3.2))
kinds = ["gene", "stratum", "line", "pathway"]
for i, k in enumerate(kinds):
    p = leave[leave.left_out == k].p.to_numpy()
    jitter = np.random.default_rng(i).uniform(-0.18, 0.18, size=len(p))
    ax.plot(i + jitter, p, "o", color=TIER_COLORS[1], ms=4, alpha=0.7, mec="none")
ax.axhline(ALPHA, color=REFERENCE, lw=1, ls="--")
ax.set_xticks(range(len(kinds)), [f"one {k}\nleft out" for k in kinds])
ax.set_ylabel("p (B = 199; descriptive)")
ax.set_title("Influence diagnostics on the real data", fontsize=9)
fig_leave.tight_layout()
plt.show()
# %% [recovery]
recovery = pd.read_csv(REAL / "recovery_curve.csv")
display(recovery)
# %% [envelope]
envelope = json.loads((ENVELOPE / "envelope_calibration.json").read_text())
env_table = pd.DataFrame([{"world": w["world"], "replicates": w["replicates"], "observed N_raw": w["observed"]["N_raw"],
                           "observed N_q": w["observed"]["N_q"], "Pr(N_raw >= 1)": w["pr_raw_ge_1"]["p"],
                           "Pr(N_raw >= 2)": w["pr_raw_ge_2"]["p"],
                           "Pr(N_raw >= observed)": w["observed_tail_raw"]["p"],
                           "upper 95%": w["observed_tail_raw"]["ci_high"],
                           "Pr(N_q >= observed)": w["observed_tail_q"]["p"]} for w in envelope]).set_index("world")
display(env_table)
targets = pd.read_csv(ENVELOPE / "per_target_rates.csv")
display(targets[targets.target.isin(["PDHA1", "CTBP1", "MPG", "SH3KBP1", "STK24"])]
        .pivot(index="target", columns="world", values="V2_p"))
fig_env, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
for ax, w in zip(axes, [e for e in envelope if e["world"] in ("primary", "depth")]):
    dist = pd.Series(w["N_raw_distribution"]).rename(index=int).sort_index()
    ax.bar(dist.index, dist.values / w["replicates"], color=TIER_COLORS[1], width=0.6)
    ax.axvline(w["observed"]["N_raw"], color=INK, lw=2)
    ax.text(w["observed"]["N_raw"], 0.55, f" observed {w['observed']['N_raw']}", fontsize=7)
    ax.set_xlabel("targets above the envelope in a panel")
    ax.set_title(f"{w['world']} world, {w['replicates']} replicates", fontsize=9)
axes[0].set_ylabel("share of outer replicates")
fig_env.suptitle("K562 envelope under the fitted common-direction model", fontsize=9)
fig_env.tight_layout()
plt.show()
# %% [summary]
summary = pd.Series({
    "tier-1 size, range": f"{size[size.tier == 1].rate.min():.4f} to {size[size.tier == 1].rate.max():.4f}",
    "benchmark power": f"{admission['benchmark']['rate']:.3f} [{admission['benchmark']['ci_low']:.3f}]",
    "tier-2 rows above nominal": ", ".join(r["row"] for r in admission["tier2_failures"]),
    "real data, deciding p": f"{real['decision']['p']:.4f}",
    "real data, primary p": f"{real['primary']['p']:.4f}",
    "reading": real["reading"],
    "envelope, Pr(N_raw >= 3) in H": f"{envelope[0]['observed_tail_raw']['p']:.3f}",
}, name="C2").to_frame()
display(summary)
# %% [save]
run_id = os.environ.get("OGFG_RUN_ID", datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_p4_notebook16")
out = RUNS / run_id
out.mkdir(parents=True, exist_ok=True)
noiseless.to_csv(out / "noiseless_properties.csv")
size.to_csv(out / "admission_size_rows.csv", index=False)
power.to_csv(out / "admission_power_rows.csv", index=False)
main.to_csv(out / "real_data_result.csv")
summary_leave.to_csv(out / "leave_out_summary.csv")
derived.to_csv(out / "derived_values.csv")
recovery.to_csv(out / "recovery_curve.csv", index=False)
env_table.to_csv(out / "envelope_calibration.csv")
summary.to_csv(out / "summary.csv")
parameters = {"admission_run": ADMISSION.name, "real_run": REAL.name, "envelope_run": ENVELOPE.name,
              "protocol_sha256": real_manifest["parameters"]["protocol_sha256"], "alpha": ALPHA,
              "kernel_python": sys.executable,
              "kernel_versions": {n: importlib.metadata.version(n) for n in ["numpy", "pandas", "matplotlib"]}}
(out / "parameters.json").write_text(json.dumps(parameters, indent=2, ensure_ascii=False) + "\n")
for name, figure in [("admission_size", fig_size), ("power_curve", fig_power), ("real_null", fig_null),
                     ("leave_out", fig_leave), ("envelope", fig_env)]:
    figure.savefig(out / f"{name}.png", dpi=150)
print("Results:", out.relative_to(ROOT), f"({len(list(out.iterdir()))} files)")
