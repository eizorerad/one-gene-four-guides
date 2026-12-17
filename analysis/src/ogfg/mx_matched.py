"""Composition-matched (CM) versions of the common-direction model and of the equal-budget transfer (protocol
mixscape-series-v1 amendment 2, A2.4; decision 044).

Every place where a pooled control mean enters `mx_model.run_target` / `mx_transfer.run_target` is replaced by the
guide's own matched mean (`mx_composition.matched_control` over the lane x replicate strata): `d["cal_by_guide"]`,
`d["build_by_guide"]`, `d["eval_by_guide"]`, each (G, programmes). Without those keys the pooled means are broadcast,
and every table equals the default path exactly (tests). `mx_model`, `mx_transfer` and `common_direction` are not changed:
the sibling series imports and hashes them.

- the model: fitted contrasts mean_i - c_i,cal; observed a_i = build sample - c_i,con, b_i = reference sample - c_i,eva;
  simulated means_i + c_i,cal - c_i,con and means_i + c_i,cal - c_i,eva; residuals unchanged;
- the transfer: reference ref_h - c_h,eva, `same` from source_h - c_h,con, a pooled query = mean over sources g of
  (source_g - c_g,con). The k = 1 arm must reproduce the matched model's observed statistics (< 1e-10). The L4
  decomposition is not recomputed (A2.4 covers L3 / L5a).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import common_direction as cd
from .guide_transfer import METRICS, pair_metrics, source_sets
from .mx_model import _numbers, split_cells

__all__ = ["baselines", "fit_common", "evaluate_real", "simulate_split", "run_model", "run_transfer"]


def baselines(d):
    """(calibration, construction, evaluation) control means per guide, each (G, programmes)."""
    G = len(d["groups"])
    out = []
    for key in ("cal", "build", "eval"):
        value = d.get(f"{key}_by_guide")
        out.append(np.broadcast_to(d[key], (G, len(d[key]))) if value is None else np.asarray(value, dtype=np.float64))
        if out[-1].shape != (G, len(d[key])):
            raise ValueError(f"{key}_by_guide must be (guides, programmes)")
    return tuple(out)


def fit_common(d, groups, scenarios):
    """`common_direction.fit_common` with R_i = mean_i - c_i,cal: each guide's cells are shifted by c_cal - c_i,cal (the
    residuals are centred within the guide, so they do not move)."""
    cal_g, _, _ = baselines(d)
    shifted = [g - (c - d["cal"]) for g, c in zip(groups, cal_g)]
    return cd.fit_common(d, shifted, scenarios)


def evaluate_real(d, assessment, weights):
    _, build_g, eval_g = baselines(d)
    a, b = [], []
    for i, (g, (matrices, _)) in enumerate(zip(assessment, weights)):
        a.append(matrices[0] @ g - build_g[i])
        b.append(matrices[1] @ g - eval_g[i])
    frame = cd.compare_responses(np.stack(a, axis=1), np.stack(b, axis=1))
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Undefined observed statistic; inspect source vectors.")
    return frame


def simulate_split(d, model, assessment, weights, cfg):
    """`mx_model.simulate_split` with the per-guide control offsets (same seeds, same order of operations)."""
    cal_g, build_g, eval_g = baselines(d)
    rows = []
    numbers = _numbers(d)
    for simulation in range(cfg.simulations):
        noise_a, noise_b = [], []
        for i, residual in enumerate(model["residuals"]):
            rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, 5003, d["target_index"], simulation, numbers[i]]))
            artificial = residual[rng.integers(0, len(residual), size=len(assessment[i]))]
            wa, wb = weights[i][0]
            noise_a.append(wa @ artificial)
            noise_b.append(wb @ artificial)
        noise_a, noise_b = np.stack(noise_a, axis=1), np.stack(noise_b, axis=1)
        for scenario, means in model["means"].items():
            a = noise_a + means[None] + cal_g[None] - build_g[None]
            b = noise_b + means[None] + cal_g[None] - eval_g[None]
            estimates = cd.compare_responses(a, b)
            if not np.isfinite(estimates.to_numpy()).all():
                raise ValueError("Undefined artificial statistic.")
            rows.append({"scenario": scenario, "simulation": simulation, **estimates.mean().to_dict()})
    return pd.DataFrame(rows)


def run_model(d, cfg):
    """`mx_model.run_target` with the matched functions above (same splits, weights and seeds)."""
    numbers = _numbers(d)
    labels = tuple(d["ids"])
    weights = [cd.sample_weights(len(g) - int(np.floor(cfg.fit_fraction * len(g))), d["target_index"], number, cfg)
               for g, number in zip(d["groups"], numbers)]
    real_frames, sim_frames, fit_rows, axis_rows, status_rows = [], [], [], [], []
    baseline_axis = None
    for split in range(cfg.splits):
        fitting, assessment, _ = split_cells(d, split, cfg)
        model = fit_common(d, fitting, cfg.scenarios)
        if split == 0 and model["identified"]:
            baseline_axis = model["axis"]
        axis_cos = model["axis"] @ baseline_axis if model["identified"] and baseline_axis is not None else np.nan
        axis_rows.append(dict(split=split, identified=model["identified"], cosine_to_split0=axis_cos,
                              singular_1=model["singular_values"][0], singular_2=model["singular_values"][1]))
        for i, guide in enumerate(labels):
            fit_rows.append(dict(split=split, guide=guide, amplitude=model["amplitudes"][i],
                                 fitting_norm=model["lengths"][i]))
        status_rows.extend(dict(split=split, scenario=s, status=model["reasons"][s]) for s in cfg.scenarios)
        real = evaluate_real(d, assessment, weights)
        real_frames.append(real.rename_axis("repeat").reset_index().assign(split=split))
        if model["means"]:
            sim_frames.append(simulate_split(d, model, assessment, weights, cfg).assign(split=split))
    real = pd.concat(real_frames, ignore_index=True)
    simulated = (pd.concat(sim_frames, ignore_index=True) if sim_frames else
                 pd.DataFrame(columns=["scenario", "simulation", "split", *cd.METRICS]))
    tables = {"observed_summary": real.drop(columns="repeat").groupby("split").mean().reset_index(),
              "simulations": simulated, "fit_summary": pd.DataFrame(fit_rows), "axes": pd.DataFrame(axis_rows),
              "model_status": pd.DataFrame(status_rows)}
    return {name: frame.assign(target=d["target"]) for name, frame in tables.items()}


def run_transfer(d, cfg):
    """`mx_transfer.run_target` with CM-centred contrasts (no L4 decomposition). Returns partitions, combination summary
    and the panel bridge against the matched `evaluate_real`."""
    _, build_g, eval_g = baselines(d)
    numbers = _numbers(d)
    G = len(d["groups"])
    if G not in (3, 4):
        raise ValueError("three or four guides are required")
    budget = cfg.construction
    arms = tuple(k for k in range(1, G) if budget % k == 0)
    labels = tuple(d["ids"])
    sizes = [len(g) - int(np.floor(cfg.fit_fraction * len(g))) for g in d["groups"]]
    weights = [cd.sample_weights(size, d["target_index"], number, cfg) for size, number in zip(sizes, numbers)]
    indices = [w[1] for w in weights]
    partitions, combos, bridges = [], [], []
    for split in range(cfg.splits):
        _, groups, _ = split_cells(d, split, cfg)
        source_means = {k: [g[ix[0][:, :budget // k]].mean(axis=1) for g, ix in zip(groups, indices)] for k in arms}
        refs = [g[ix[1]].mean(axis=1) - eval_g[h] for h, (g, ix) in enumerate(zip(groups, indices))]
        parts = []
        for h in range(G):
            same = pair_metrics(source_means[1][h] - build_g[h], refs[h])
            for k in arms:
                members = []
                for sources in source_sets(h, k, G):
                    query = np.mean([source_means[k][g] - build_g[g] for g in sources], axis=0)
                    m = pair_metrics(query, refs[h])
                    m.update(same_cosine=same["cosine"], same_mse=same["mse"], same_rmse=same["rmse"],
                             excess_cosine=m["cosine"] - same["cosine"])
                    frame = pd.DataFrame(m)
                    if not np.isfinite(frame.to_numpy()).all():
                        raise ValueError(f"Undefined comparison: {d['target']}/{split}/{h}/{sources}")
                    members.append(frame)
                    combos.append(dict(split=split, heldout=labels[h], k=k,
                                       sources="+".join(labels[g] for g in sources), **frame.mean().to_dict()))
                arm = pd.DataFrame(np.mean([x.to_numpy() for x in members], axis=0), columns=METRICS)
                arm.insert(0, "repeat", np.arange(cfg.repeats))
                parts.append(arm.assign(split=split, heldout=labels[h], k=k))
        part = pd.concat(parts, ignore_index=True)
        single = part.loc[part.k == 1].groupby("repeat")[list(METRICS)].mean()
        observed = evaluate_real(d, groups, weights)
        for new, former in dict(cosine="other", same_cosine="same", excess_cosine="E", rmse="other_RMSE",
                                same_rmse="same_RMSE").items():
            error = float(np.max(np.abs(single[new].to_numpy() - observed[former].to_numpy())))
            if error >= 1e-10:
                raise AssertionError(f"matched panel bridge failed: {d['target']}/{split}/{new}: {error}")
            bridges.append(dict(split=split, metric=new, maximum_absolute_error=error))
        partitions.append(part)
    repeated = pd.concat(partitions, ignore_index=True)
    base = repeated.loc[repeated.k == 1, ["split", "repeat", "heldout", *METRICS]]
    paired = repeated.merge(base, on=["split", "repeat", "heldout"], suffixes=("", "_k1"), validate="many_to_one")
    for m in ("cosine", "mse", "rmse"):
        repeated["delta_" + m] = paired[m].to_numpy() - paired[m + "_k1"].to_numpy()
    out = dict(partitions=repeated, combination_summary=pd.DataFrame(combos), panel_bridge=pd.DataFrame(bridges))
    return {name: frame.assign(target=d["target"]) for name, frame in out.items()}
