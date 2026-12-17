"""The common-direction model of notebooks 05-07 for G guides with seeds keyed to guide numbers (protocol
mixscape-series-v1 §5 rows mx02 / mx04, Amendment 1 A1.4 / A1.9).

`common_direction` already handles any G in its arithmetic (`compare_responses`, `fit_common`, `evaluate_real`,
`compare_models`), but seeds each guide by its position. Here every seed that names a guide uses
`d["guide_numbers"][i]` (k - 1 of `<target>g<k>`) instead, so gating out a thin guide never moves the cells or the
resampled noise of another guide. With guide numbers 0 .. G - 1 every table equals `common_direction.run_target`
exactly (test). The fitting split, assessment weights and simulation seeds keep the K562 tags 5001 / 6001 / 5002 /
5003, with `target_index` = the series' gene_number.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common_direction import METRICS, Settings, compare_models, compare_responses, evaluate_real, fit_common, sample_weights

__all__ = ["Settings", "split_cells", "simulate_split", "run_target", "compare_models", "envelope_table"]


def _numbers(d):
    numbers = list(d.get("guide_numbers", range(len(d["groups"]))))
    if len(numbers) != len(d["groups"]) or len(set(numbers)) != len(numbers):
        raise ValueError("every guide needs its own number")
    return numbers


def split_cells(d, split_id, cfg):
    fitting, assessment, orders = [], [], []
    for g, number in zip(d["groups"], _numbers(d)):
        seed = ([cfg.seed, 5001, d["target_index"], number] if split_id == 0 else
                [cfg.seed, 6001, d["target_index"], split_id, number])
        order = np.random.default_rng(np.random.SeedSequence(seed)).permutation(len(g))
        cut = int(np.floor(cfg.fit_fraction * len(g)))
        if len(g) - cut < cfg.construction + cfg.reference or cut < 2:
            raise ValueError(f"{d['target']}: a guide has too few cells for the fitting reserve and the budget")
        fitting.append(g[order[:cut]])
        assessment.append(g[order[cut:]])
        orders.append(order.astype(np.int32))
    return fitting, assessment, orders


def simulate_split(d, model, assessment, weights, cfg):
    """`common_direction.simulate_split` with the simulation seeds keyed to guide numbers."""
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
            a = noise_a + means[None] + d["cal"] - d["build"]
            b = noise_b + means[None] + d["cal"] - d["eval"]
            estimates = compare_responses(a, b)
            if not np.isfinite(estimates.to_numpy()).all():
                raise ValueError("Undefined artificial statistic.")
            rows.append({"scenario": scenario, "simulation": simulation, **estimates.mean().to_dict()})
    return pd.DataFrame(rows)


def run_target(d, cfg, progress=None):
    """`common_direction.run_target` with guide-number seeds; labels are the authors' guide names."""
    numbers = _numbers(d)
    labels = tuple(d["ids"])
    weights = [sample_weights(len(g) - int(np.floor(cfg.fit_fraction * len(g))), d["target_index"], number, cfg)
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
        if progress and (split + 1) % 5 == 0:
            progress(f"{d['target']}: splits {split + 1}/{cfg.splits}")
    real = pd.concat(real_frames, ignore_index=True)
    simulated = (pd.concat(sim_frames, ignore_index=True) if sim_frames else
                 pd.DataFrame(columns=["scenario", "simulation", "split", *METRICS]))
    tables = {"observed_summary": real.drop(columns="repeat").groupby("split").mean().reset_index(),
              "simulations": simulated, "fit_summary": pd.DataFrame(fit_rows), "axes": pd.DataFrame(axis_rows),
              "model_status": pd.DataFrame(status_rows)}
    return {name: frame.assign(target=d["target"]) for name, frame in tables.items()}


def envelope_table(comparison: pd.DataFrame, scenario: str = "original_norms") -> pd.DataFrame:
    """Protocol A1.4 (L3, L5a): per unit, splits whose observed E exceeds the highest 95 % model quantile over all 20
    splits of the scenario; an unavailable split counts as not above. Also the precision gap (observed - model `same`)."""
    rows = []
    for target, g in comparison[comparison.scenario == scenario].groupby("target"):
        available = g.status.eq("available")
        top = g.loc[available, "E_q95"].max() if available.any() else np.nan
        above = int((available & (g.observed_E > top)).sum()) if np.isfinite(top) else 0
        rows.append(dict(target=target, splits=len(g), available_splits=int(available.sum()), highest_upper_bound=top,
                         above_every_split_range=above, above_own_range=int((available & (g.observed_E > g.E_q95)).sum()),
                         observed_E_median=float(g.observed_E.median()),
                         same_gap_median=float((g.observed_same - g.model_same)[available].median()) if available.any() else np.nan))
    return pd.DataFrame(rows)
