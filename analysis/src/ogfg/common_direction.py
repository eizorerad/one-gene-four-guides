"""Conditional common-direction experiments developed in notebooks 05–06.

Pure numerical functions are separated from the CLI and report notebook.
This module does not turn predictive ranges or overlapping splits into tests.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .io import load_cells, load_counts_csc, load_genes, load_yaml, read_gmt

LABELS = ("g1", "g2", "g3", "g4")
METRICS = ("same", "other", "E", "same_RMSE", "other_RMSE", "construction_norm", "reference_norm")


@dataclass(frozen=True)
class Settings:
    seed: int = 20260908
    construction: int = 60
    reference: int = 60
    repeats: int = 100
    fit_fraction: float = 0.4
    splits: int = 20
    simulations: int = 250
    scenarios: tuple = ("fitted", "original_norms", "zero")
    detection_fraction: float = 0.01
    programme_min_genes: int = 10

    def __post_init__(self):
        if not 0 < self.fit_fraction < 1:
            raise ValueError("Fitting fraction must be inside (0,1).")
        for name in ("construction", "reference", "repeats", "splits", "simulations", "programme_min_genes"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if not self.scenarios or len(set(self.scenarios)) != len(self.scenarios):
            raise ValueError("Scenarios must be nonempty and unique.")
        if set(self.scenarios) - {"fitted", "original_norms", "zero"}:
            raise ValueError("Unknown scenario.")


def prepare_data(root: Path, targets, cfg: Settings):
    """Reproduce float32 notebook scores, checking all-gene totals before subsetting."""
    source = root / "data/interim/K562_Day14_CRISPRi"
    metadata = load_cells(source)
    genes = load_genes(source)["gene"]
    cohort = load_yaml(root / "config/cohort.yml")["genes"]
    panel = sorted(cohort)
    if not set(targets) <= set(panel):
        raise ValueError("Requested targets outside the fixed four-guide cohort.")
    for target in targets:
        observed = metadata.loc[metadata.target == target].groupby("Guide").size().to_dict()
        expected = {g["guide_id"]: g["cells_published"] for g in cohort[target]["guides"]}
        if observed != expected:
            raise ValueError(f"Guide identities/coverage changed for {target}.")
    pool_all = pd.Series("perturbation", index=metadata.index)
    for k, (_, group) in enumerate(metadata.loc[metadata.is_control].groupby("Guide", sort=True)):
        rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, k]))
        for name, ix in zip(["calibration", "construction", "evaluation"],
                            np.array_split(rng.permutation(group.index), 3)):
            pool_all.loc[ix] = name
    selected = (metadata.is_control | metadata.target.isin(targets)).to_numpy()
    meta = metadata.loc[selected].reset_index(drop=True)
    pool = pool_all.loc[selected].reset_index(drop=True)
    cal, con, eva = [np.flatnonzero(pool == p) for p in ("calibration", "construction", "evaluation")]
    assert len(set(cal) | set(con) | set(eva)) == meta.is_control.sum()
    all_counts = load_counts_csc(source)
    X = all_counts[:, selected].T.tocsr()
    del all_counts
    assert np.array_equal(np.asarray(X.sum(axis=1)).ravel(), meta.total_counts.to_numpy())
    hallmark = {p: set(gs) for p, gs in read_gmt(root / "data/raw/msigdb/h.all.v2025.1.Hs.symbols.gmt").items()}
    wanted = set.union(*hallmark.values()) | set(targets)
    gene_indices = np.flatnonzero(genes.isin(wanted))
    symbols = pd.Index(genes.iloc[gene_indices])
    X = X[:, gene_indices]
    detection = np.asarray(X[cal].getnnz(axis=0)).ravel() / len(cal)
    measurable = detection >= cfg.detection_fraction
    Y = sparse.diags(10_000 / meta.total_counts.to_numpy()) @ X.astype(np.float32)
    Y.data = np.log1p(Y.data)
    Y = Y.astype(np.float32).tocsr()
    del X
    names = sorted(hallmark)
    membership = np.array([[g in hallmark[p] and measurable[i] for p in names]
                           for i, g in enumerate(symbols)], dtype=np.float32)
    data, coverage, programme_rows, scales = {}, [], [], []
    for target in targets:
        members = membership.copy()
        members[symbols.get_loc(target)] = 0
        n = members.sum(axis=0)
        keep = n >= cfg.programme_min_genes
        scores = (Y @ sparse.csr_matrix(members[:, keep])).toarray() / n[keep]
        scale = scores[cal].std(axis=0, ddof=1)
        valid = np.isfinite(scale) & (scale > 0)
        if not valid.any():
            raise ValueError(f"No measurable programmes for {target}.")
        z = scores[:, valid] / scale[valid]
        retained = np.array(names)[keep][valid]
        ids = sorted(meta.loc[meta.target == target, "Guide"].unique())
        rows = [np.flatnonzero(meta.Guide.to_numpy() == g) for g in ids]
        d = {"target": target, "target_index": panel.index(target), "ids": ids,
             "cells": [meta.cell.iloc[r].to_numpy() for r in rows],
             "groups": [z[r].astype(np.float64) for r in rows], "names": retained,
             "cal": z[cal].mean(axis=0, dtype=np.float64),
             "build": z[con].mean(axis=0, dtype=np.float64),
             "eval": z[eva].mean(axis=0, dtype=np.float64), "scale": scale[valid]}
        data[target] = d
        for i, g in enumerate(d["groups"]):
            fitting = int(np.floor(cfg.fit_fraction * len(g)))
            if fitting < 2 or len(g) - fitting < cfg.construction + cfg.reference:
                raise ValueError(f"Insufficient fitting/assessment cells: {target}/{LABELS[i]}.")
            coverage.append(dict(target=target, guide=LABELS[i], Guide=ids[i], total=len(g),
                                 fitting=fitting, assessment=len(g) - fitting))
        for name, count in zip(names, n):
            programme_rows.append(dict(target=target, programme=name, genes=int(count), retained=name in retained))
        scales.extend(dict(target=target, programme=p, scale=d["scale"][i], calibration=d["cal"][i],
                           construction=d["build"][i], evaluation=d["eval"][i]) for i, p in enumerate(retained))
    tables = {"coverage": pd.DataFrame(coverage), "programme_coverage": pd.DataFrame(programme_rows),
              "control_scales": pd.DataFrame(scales),
              "gene_detection": pd.DataFrame({"gene": symbols, "calibration_detection": detection, "measurable": measurable}),
              "control_pools": meta.loc[meta.is_control, ["cell", "Guide"]].assign(pool=pool.loc[meta.is_control].to_numpy())}
    audit = dict(source_cells=len(metadata), source_genes=len(genes), selected_cells=len(meta),
                 selected_genes=len(symbols), control_cells=int(meta.is_control.sum()),
                 control_pools={p: int((pool == p).sum()) for p in ("calibration", "construction", "evaluation")})
    return data, tables, audit


def split_cells(d, split_id, cfg):
    fitting, assessment, orders = [], [], []
    for i, g in enumerate(d["groups"]):
        seed = ([cfg.seed, 5001, d["target_index"], i] if split_id == 0 else
                [cfg.seed, 6001, d["target_index"], split_id, i])
        order = np.random.default_rng(np.random.SeedSequence(seed)).permutation(len(g))
        cut = int(np.floor(cfg.fit_fraction * len(g)))
        assert np.array_equal(np.sort(order), np.arange(len(g)))
        assert len(g) - cut >= cfg.construction + cfg.reference
        fitting.append(g[order[:cut]])
        assessment.append(g[order[cut:]])
        orders.append(order.astype(np.int32))
    return fitting, assessment, orders


def compare_responses(a, b):
    """Repeats × G guides × programmes; six ordered off-diagonals when G=3.

    The original G=4 path keeps exactly the same arithmetic.
    """
    na, nb = np.linalg.norm(a, axis=2), np.linalg.norm(b, axis=2)
    denominator = na[:, :, None] * nb[:, None, :]
    valid = (na[:, :, None] > 1e-12) & (nb[:, None, :] > 1e-12)
    cosine = 1 - np.clip(np.divide(np.einsum("rip,rjp->rij", a, b), denominator,
        out=np.full_like(denominator, np.nan), where=valid), -1, 1)
    rmse = np.sqrt(((a[:, :, None, :] - b[:, None, :, :]) ** 2).mean(axis=3))
    off = ~np.eye(a.shape[1], dtype=bool)
    same, other = np.diagonal(cosine, axis1=1, axis2=2).mean(axis=1), cosine[:, off].mean(axis=1)
    return pd.DataFrame({"same": same, "other": other, "E": other - same,
        "same_RMSE": np.diagonal(rmse, axis1=1, axis2=2).mean(axis=1),
        "other_RMSE": rmse[:, off].mean(axis=1),
        "construction_norm": na.mean(axis=1), "reference_norm": nb.mean(axis=1)})


def fit_common(d, groups, scenarios):
    R = np.vstack([g.mean(axis=0) - d["cal"] for g in groups])
    u, s, vh = np.linalg.svd(R, full_matrices=False)
    assert np.allclose((u * s) @ vh, R, atol=1e-10, rtol=0)
    axis = vh[0] * (1 if vh[0] @ R.mean(axis=0) >= 0 else -1)
    lengths, amplitudes = np.linalg.norm(R, axis=1), R @ axis
    identified = bool(s[0] > 1e-12 and s[0] > s[1] * (1 + 1e-8))
    if identified:
        _, eigenvectors = np.linalg.eigh(R @ R.T)
        check_axis = R.T @ eigenvectors[:, -1]
        check_axis /= np.linalg.norm(check_axis)
        assert np.isclose(abs(axis @ check_axis), 1, atol=1e-10, rtol=0)
    residuals = [(g - g.mean(axis=0)) * np.sqrt(len(g) / (len(g) - 1)) for g in groups]
    for g, r in zip(groups, residuals):
        assert np.allclose(r.mean(axis=0), 0, atol=1e-10, rtol=0)
        assert np.allclose(r.T @ r / len(g), np.cov(g, rowvar=False), atol=1e-10, rtol=0)
    means, reasons = {}, {}
    for scenario, strength in [("fitted", amplitudes), ("original_norms", lengths)]:
        reason = ("axis_unidentified" if not identified else
                  "nonpositive_amplitude" if (strength <= 0).any() else
                  "numerically_zero_amplitude" if (strength <= 1e-12).any() else "available")
        if scenario not in scenarios:
            continue
        reasons[scenario] = reason
        if reason == "available":
            means[scenario] = strength[:, None] * axis
            exact = compare_responses(means[scenario][None], means[scenario][None])
            assert np.allclose(exact[["same", "other", "E"]], 0, atol=1e-10, rtol=0)
    if "zero" in scenarios:
        means["zero"] = np.zeros_like(R)
        reasons["zero"] = "available"
    return dict(axis=axis, R=R, singular_values=s, identified=identified,
                lengths=lengths, amplitudes=amplitudes, residuals=residuals,
                means=means, reasons=reasons)

def sample_weights(size, target_index, guide_number, cfg):
    orders = np.array([np.random.default_rng(np.random.SeedSequence(
        [cfg.seed, 5002, target_index, repeat, guide_number])).permutation(size)
        for repeat in range(cfg.repeats)])
    ref, build = orders[:, :cfg.reference], orders[:, cfg.reference:cfg.reference + cfg.construction]
    assert all(not np.intersect1d(a, b).size for a, b in zip(build, ref))
    matrices = []
    for indices in [build, ref]:
        count = indices.shape[1]
        matrix = sparse.csr_matrix((np.full(indices.size, 1 / count),
            (np.repeat(np.arange(cfg.repeats), count), indices.ravel())), shape=(cfg.repeats, size))
        assert np.allclose(np.asarray(matrix.sum(axis=1)).ravel(), 1, atol=1e-12)
        matrices.append(matrix)
    return matrices, (build, ref)



def evaluate_real(d, assessment, weights):
    a, b = [], []
    for g, (matrices, indices) in zip(assessment, weights):
        for W, ix in zip(matrices, indices):
            assert np.allclose(W @ g, g[ix].mean(axis=1), atol=1e-10, rtol=0)
        a.append(matrices[0] @ g - d["build"])
        b.append(matrices[1] @ g - d["eval"])
    frame = compare_responses(np.stack(a, axis=1), np.stack(b, axis=1))
    assert np.isfinite(frame.to_numpy()).all(), "Undefined observed statistic; inspect source vectors."
    return frame


def simulate_split(d, model, assessment, weights, cfg):
    """One row per scenario and complete artificial assessment dataset."""
    rows = []
    for simulation in range(cfg.simulations):
        noise_a, noise_b = [], []
        for i, residual in enumerate(model["residuals"]):
            rng = np.random.default_rng(np.random.SeedSequence(
                [cfg.seed, 5003, d["target_index"], simulation, i]))
            artificial = residual[rng.integers(0, len(residual), size=len(assessment[i]))]
            wa, wb = weights[i][0]
            noise_a.append(wa @ artificial)
            noise_b.append(wb @ artificial)
        noise_a, noise_b = np.stack(noise_a, axis=1), np.stack(noise_b, axis=1)
        for scenario, means in model["means"].items():
            a = noise_a + means[None] + d["cal"] - d["build"]
            b = noise_b + means[None] + d["cal"] - d["eval"]
            estimates = compare_responses(a, b)
            assert np.isfinite(estimates.to_numpy()).all(), "Undefined artificial statistic."
            rows.append({"scenario": scenario, "simulation": simulation, **estimates.mean().to_dict()})
    return pd.DataFrame(rows)


def run_target(d, cfg, progress=None):
    """Run all prescribed splits of one target; return tables and exact permutations."""
    labels = tuple(f"g{i + 1}" for i in range(len(d["groups"])))
    weights = [sample_weights(len(g) - int(np.floor(cfg.fit_fraction * len(g))), d["target_index"], i, cfg)
               for i, g in enumerate(d["groups"])]
    real_frames, sim_frames, fit_rows, axis_rows, status_rows, orders = [], [], [], [], [], {}
    baseline_axis = None
    for split in range(cfg.splits):
        fitting, assessment, split_orders = split_cells(d, split, cfg)
        model = fit_common(d, fitting, cfg.scenarios)
        if split == 0 and model["identified"]:
            baseline_axis = model["axis"]
        for i, order in enumerate(split_orders):
            orders[f"split{split:02d}_{labels[i]}"] = order
        axis_cos = model["axis"] @ baseline_axis if model["identified"] and baseline_axis is not None else np.nan
        axis_rows.append(dict(split=split, identified=model["identified"], cosine_to_split0=axis_cos,
            singular_1=model["singular_values"][0], singular_2=model["singular_values"][1],
            **dict(zip(d["names"], model["axis"]))))
        for i, guide in enumerate(labels):
            fit_rows.append(dict(split=split, guide=guide, amplitude=model["amplitudes"][i],
                fitting_norm=model["lengths"][i], **dict(zip(d["names"], model["R"][i]))))
        status_rows.extend(dict(split=split, scenario=s, status=model["reasons"][s]) for s in cfg.scenarios)
        real = evaluate_real(d, assessment, weights)
        real_frames.append(real.rename_axis("repeat").reset_index().assign(split=split))
        if model["means"]:
            simulated = simulate_split(d, model, assessment, weights, cfg)
            paired = simulated.pivot(index="simulation", columns="scenario", values="same_RMSE").to_numpy()
            assert np.allclose(paired, paired[:, :1], atol=1e-12, rtol=0)
            sim_frames.append(simulated.assign(split=split))
        if progress and (split + 1) % 5 == 0:
            progress(f"{d['target']}: splits {split + 1}/{cfg.splits}")
    real = pd.concat(real_frames, ignore_index=True)
    simulated = (pd.concat(sim_frames, ignore_index=True) if sim_frames else
                 pd.DataFrame(columns=["scenario", "simulation", "split", *METRICS]))
    tables = {"observed_partitions": real, "observed_summary": real.drop(columns="repeat").groupby("split").mean().reset_index(),
              "simulations": simulated, "fit_summary": pd.DataFrame(fit_rows), "axes": pd.DataFrame(axis_rows),
              "model_status": pd.DataFrame(status_rows)}
    tables = {name: frame.assign(target=d["target"]) for name, frame in tables.items()}
    tables["cell_index"] = pd.concat([pd.DataFrame({"guide": label, "Guide": guide_id,
        "position_in_source": np.arange(len(cells)), "cell": cells})
        for label, guide_id, cells in zip(labels, d["ids"], d["cells"])], ignore_index=True)
    return tables, orders


def compare_models(observed, simulated, status):
    """Retain unavailable rows; conditional quantiles are not significance thresholds."""
    keys = ["target", "split", "scenario"]
    if simulated.empty:
        predicted = pd.DataFrame(columns=keys + ["model_E", "E_q05", "E_q95", "model_same", "model_other", "model_same_RMSE", "model_norm"])
    else:
        predicted = simulated.groupby(keys).agg(
            model_E=("E", "mean"), E_q05=("E", lambda x: x.quantile(.05)), E_q95=("E", lambda x: x.quantile(.95)),
            model_same=("same", "mean"), model_other=("other", "mean"), model_same_RMSE=("same_RMSE", "mean"),
            model_norm=("construction_norm", "mean")).reset_index()
    comparison = status.merge(predicted, on=keys, how="left", validate="one_to_one")
    for column in predicted.columns.difference(keys):
        comparison[column] = comparison[column].astype(float)
    comparison = comparison.merge(observed.rename(columns={m: "observed_" + m for m in METRICS}),
                                  on=["target", "split"], validate="many_to_one")
    for metric in ("E", "same", "same_RMSE"):
        comparison[metric + "_gap"] = comparison["observed_" + metric] - comparison["model_" + metric]
    rows = []
    for (target, scenario), group in comparison.groupby(["target", "scenario"]):
        available = group.status.eq("available")
        row = dict(target=target, scenario=scenario, total_splits=len(group), available_splits=int(available.sum()),
                   unavailable_splits=int((~available).sum()))
        for metric in ("observed_E", "model_E", "E_gap", "observed_same", "model_same", "same_gap",
                       "observed_construction_norm", "model_norm", "same_RMSE_gap"):
            values = group[metric]
            stats = (values.median(), values.min(), values.max()) if values.notna().any() else (np.nan, np.nan, np.nan)
            row.update(dict(zip([metric + "_median", metric + "_min", metric + "_max"], stats)))
        modeled = group.loc[available]
        row.update(above_range=int((modeled.observed_E > modeled.E_q95).sum()),
                   within_range=int(modeled.observed_E.between(modeled.E_q05, modeled.E_q95).sum()),
                   below_range=int((modeled.observed_E < modeled.E_q05).sum()))
        rows.append(row)
    return comparison, pd.DataFrame(rows)
