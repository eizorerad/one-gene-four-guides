"""Exploratory notebook-10 expression bridge; no culture-level inference.

The Hallmark representation is the notebook-01/01.5 representation, including
the historical notebook control split (which differs from pools.py).  Depth
adjustment is a sensitivity with the original programme scales retained.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .io import read_gmt, load_yaml

POOL_SEED = 20260908
CASES = {"CTBP1": (3, None), "PDHA1": (2, 3), "COTL1": (1, None)}


def historical_pools(meta: pd.DataFrame) -> np.ndarray:
    """Exactly the split used in scripts/nb01_5/code.py, not pools.py."""
    pool = np.full(len(meta), "perturbation", dtype=object)
    for k, (_, group) in enumerate(meta.loc[meta.is_control].groupby("Guide", sort=True)):
        rng = np.random.default_rng(np.random.SeedSequence([POOL_SEED, k]))
        for name, rows in zip(("calibration", "construction", "evaluation"),
                              np.array_split(rng.permutation(group.index), 3)):
            pool[rows] = name
    return pool


def verify_guide_labels(guides, targets, coordinates):
    """Prevent silently switching the frozen g1..g4 motif/expression identities."""
    expected = pd.DataFrame([dict(gene=target, guide=f"g{i+1}", guide_id=guide)
        for target in targets for i, guide in enumerate(g for g in guides if g.startswith(target + "_"))])
    columns = ["gene", "guide", "guide_id"]
    observed = coordinates[columns].sort_values("guide_id").reset_index(drop=True)
    expected = expected.sort_values("guide_id").reset_index(drop=True)
    if len(observed) != 64 or not observed.guide_id.is_unique or not observed.equals(expected):
        raise ValueError("Frozen cohort guide labels do not match the genomic-coordinate guide labels.")
    return expected


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(1 - np.clip(a @ b / denom, -1, 1)) if denom > 0 else float("nan")


def contrast(weights: np.ndarray, means: np.ndarray, variance_of_mean: np.ndarray):
    """Independent guide-cell groups; weights include equal-weight other guides."""
    return weights @ means, np.sqrt(weights**2 @ variance_of_mean)


def residualise(values: np.ndarray, depth: np.ndarray, calibration: np.ndarray):
    """Fit depth slope ONLY in calibration controls; retain original units."""
    x = np.asarray(depth, float) - np.mean(depth[calibration])
    slope = x[calibration] @ values[calibration] / (x[calibration] @ x[calibration])
    return values - x[:, None] * slope, slope


def normalise_chunk(counts, totals):
    y = (sparse.diags(10000.0 / np.asarray(totals, float)) @ counts.astype(np.float32)).tocsr()
    y.data = np.log1p(y.data)
    return y.astype(np.float32)


def prepare(root: Path, chunk_size: int = 4000):
    """One sparse chunk pass: cell programme sums and full-gene sufficient stats."""
    data = root / "data/interim/K562_Day14_CRISPRi"
    meta = pd.read_csv(data / "cells.csv")
    genes = pd.Index(pd.read_csv(data / "genes_all.csv").gene)
    assert genes.is_unique and meta.cell.is_unique
    cfg = load_yaml(root / "config/cohort.yml")["genes"]
    guides = [v["guide_id"] for target in sorted(cfg) for v in cfg[target]["guides"]]
    assert len(guides) == 64
    pool = historical_pools(meta)
    cal = np.flatnonzero(pool == "calibration")
    con = np.flatnonzero(pool == "construction")
    eva = np.flatnonzero(pool == "evaluation")
    indices = np.memmap(data / "counts_csc_i.int32.bin", dtype="<i4", mode="r")
    values = np.memmap(data / "counts_csc_x.int32.bin", dtype="<i4", mode="r")
    indptr = np.fromfile(data / "counts_csc_p.float64.bin", dtype="<f8").astype(np.int32)
    counts = sparse.csr_matrix((values, indices, indptr), shape=(len(meta), len(genes)), copy=False)
    assert (values > 0).all(), "Detection uses positive sparse entries."
    totals = meta.total_counts.to_numpy()
    assert np.array_equal(np.asarray(counts.sum(axis=1)).ravel(), totals)
    measurable = np.asarray(counts[cal].getnnz(axis=0)).ravel() / len(cal) >= .01
    hallmark = read_gmt(root / "data/raw/msigdb/h.all.v2025.1.Hs.symbols.gmt")
    programmes = sorted(hallmark)
    membership = np.array([[g in hallmark[p] and measurable[i] for p in programmes]
                           for i, g in enumerate(genes)], dtype=np.float32)
    M = sparse.csr_matrix(membership)
    group_names = pd.Index(["calibration", "construction", "evaluation", *guides, "OTHER"])
    group_labels = np.where(meta.is_control, pool, meta.Guide)
    group_index = group_names.get_indexer(group_labels)
    group_index[group_index < 0] = len(group_names) - 1
    group_n = np.bincount(group_index, minlength=len(group_names))
    group_sum = np.zeros((len(group_names), len(genes)), float)
    group_sq = np.zeros_like(group_sum)
    group_detect = np.zeros_like(group_sum)
    log_depth = np.log2(totals)
    x = log_depth - log_depth[cal].mean()
    gene_xy = np.zeros(len(genes), float)
    cell_sums = np.empty((len(meta), len(programmes)), np.float32)
    target_idx = genes.get_indexer(sorted(cfg))
    cell_target_y = np.empty((len(meta), len(cfg)), np.float32)
    linear_target_sum = np.zeros((len(group_names), len(cfg)), float)
    for start in range(0, len(meta), chunk_size):
        stop = min(start + chunk_size, len(meta))
        y = normalise_chunk(counts[start:stop], totals[start:stop])
        cell_sums[start:stop] = (y @ M).toarray()
        cell_target_y[start:stop] = y[:, target_idx].toarray()
        indicator = sparse.csr_matrix((np.ones(stop - start),
            (group_index[start:stop], np.arange(stop - start))), shape=(len(group_names), stop - start))
        group_sum += (indicator @ y).toarray()
        linear_target_sum += indicator @ np.expm1(cell_target_y[start:stop])
        c = pool[start:stop] == "calibration"
        gene_xy += np.asarray(y[c].T @ x[start:stop][c]).ravel()
        y.data **= 2
        group_sq += (indicator @ y).toarray()
        y.data[:] = 1
        group_detect += (indicator @ y).toarray()
    mean = group_sum / group_n[:, None]
    variance = np.maximum((group_sq - group_n[:, None] * mean**2) / (group_n[:, None] - 1), 0)
    beta = gene_xy / (x[cal] @ x[cal])
    group_x = np.bincount(group_index, weights=x) / group_n
    detect = group_detect / group_n[:, None]
    ctrl_n = group_n[:3].sum()
    control_detect = group_detect[:3].sum(axis=0) / ctrl_n
    control_mean = group_sum[:3].sum(axis=0) / ctrl_n
    return dict(meta=meta, genes=genes, guides=guides, targets=sorted(cfg), pool=pool,
        cal=cal, con=con, eva=eva, membership=membership, programmes=np.array(programmes),
        sums=cell_sums, target_y=cell_target_y, group_names=group_names, group_n=group_n,
        mean=mean, variance=variance, detect=detect, beta=beta, group_x=group_x,
        log_depth=log_depth, control_detect=control_detect, control_mean=control_mean,
        linear_target_mean=linear_target_sum / group_n[:, None])


def target_scores(d, target):
    j = d["genes"].get_loc(target)
    t = d["targets"].index(target)
    members = d["membership"].copy()
    members[j] = 0
    n = members.sum(axis=0)
    keep = n >= 10
    # Float64 after historical float32 sums, same gene filter and target exclusion.
    score = (d["sums"].astype(float) - d["target_y"][:, [t]].astype(float) * d["membership"][[j]])[:, keep] / n[keep]
    sigma = score[d["cal"]].std(axis=0, ddof=1)
    good = np.isfinite(sigma) & (sigma > 0)
    assert good.all(), "Unexpected invalid scale; report rather than silently prune."
    z = score / sigma
    adjusted, beta = residualise(z, d["log_depth"], d["cal"])
    return z, adjusted, sigma, members[:, keep], n[keep], d["programmes"][keep], beta


def sample_indices(lengths, seed, target_number, n=120, nref=60, repeats=200):
    """Same deterministic draws reused for original and depth sensitivity."""
    result = []
    for repeat in range(repeats):
        draw = []
        for j, size in enumerate(lengths):
            if size < n + nref:
                raise ValueError("Insufficient cells for disjoint source/reference.")
            rng = np.random.default_rng(np.random.SeedSequence([seed, 10, target_number, repeat, j]))
            order = rng.permutation(size)
            draw.append((order[:n], order[n:n+nref]))
        result.append(draw)
    return result


def sample_summary(groups, con_mean, eva_mean, draws):
    """Pair distance n/n; same-guide uses disjoint n/60 as a separate yardstick."""
    pair_samples = {pair: [] for pair in combinations(range(4), 2)}
    delta_samples = {pair: [] for pair in pair_samples}
    same = [[] for _ in groups]
    for draw in draws:
        source = np.array([g[a].mean(axis=0) - con_mean for g, (a, _) in zip(groups, draw)])
        reference = np.array([g[b].mean(axis=0) - eva_mean for g, (_, b) in zip(groups, draw)])
        for i in range(4):
            same[i].append(cosine_distance(source[i], reference[i]))
        for pair in pair_samples:
            i, j = pair
            pair_samples[pair].append(cosine_distance(source[i], source[j]))
            delta_samples[pair].append(source[i] - source[j])
    return {p: np.asarray(v) for p, v in pair_samples.items()}, {p: np.asarray(v) for p, v in delta_samples.items()}, np.asarray(same)


def load_collectri(path):
    """CollecTRI-selected OmniPath snapshot, conservative unambiguous signs.

    The endpoint integrates evidence across resources; those integrated signs
    are retained and this is recorded, never represented as K562 validation.
    Complex names remain intact; conflicting or unsigned edges are excluded.
    """
    raw = pd.read_csv(path, sep="\t")
    stim = raw.is_stimulation.astype(str).str.lower().isin(["true", "1"])
    inhib = raw.is_inhibition.astype(str).str.lower().isin(["true", "1"])
    net = raw.loc[stim ^ inhib, ["source_genesymbol", "target_genesymbol"]].copy()
    net.columns = ["source", "target"]
    net["weight"] = np.where(stim[stim ^ inhib], 1.0, -1.0)
    net = net.dropna().drop_duplicates()
    conflicts = net.groupby(["source", "target"]).weight.transform("nunique") > 1
    net = net.loc[~conflicts].sort_values(["source", "target"]).reset_index(drop=True)
    return net, dict(raw_edges=len(raw), signed_unambiguous_edges=len(net),
        excluded_unsigned_or_conflicting_rows=len(raw) - len(net),
        source="CollecTRI-selected OmniPath human endpoint snapshot; integrated OmniPath signs",
        complexes="retained as source names, not split", tf_count=int(net.source.nunique()))


def regulon_scores(delta, genes, network, min_targets=5):
    """Descriptive signed target mean and ULM t score over measured genes.

    Implements the ULM equation directly, independently checked against OLS.
    No gene-independence p-values or biological significance are asserted.
    """
    genes = pd.Index(genes)
    y = np.asarray(delta, float)
    yc = y - y.mean()
    syy = yc @ yc
    rows = []
    for source, net in network.loc[network.target.isin(genes)].groupby("source", sort=True):
        if len(net) < min_targets:
            continue
        ii = genes.get_indexer(net.target)
        weight = net.weight.to_numpy(float)
        # Non-target genes have x=0, and the fitted model has an intercept.
        sx = weight.sum()
        sxx = weight @ weight - sx**2 / len(genes)
        sxy = weight @ yc[ii]
        slope = sxy / sxx
        rss = max(syy - sxy**2 / sxx, 0)
        t = slope / np.sqrt(rss / (len(genes) - 2) / sxx) if rss > 0 else np.nan
        signed = weight * y[ii]
        rows.append(dict(TF=source, n_targets=len(net), signed_mean_delta_log1p=float(signed.mean()),
            ulm_t_descriptive=float(t), fraction_targets_signed_positive=float((signed > 0).mean())))
    return pd.DataFrame(rows)


def analyse(d, network, seed=20260930, n=120, repeats=200):
    tables = {name: [] for name in ("guide_vectors", "guide_vs_others", "pairwise_contrasts", "pair_summary",
        "guide_summary", "case_programmes", "case_gene_contributions", "regulon_coherence", "membership")}
    additive_errors = []
    norm_checks = []
    for ti, target in enumerate(d["targets"]):
        ids = [g for g in d["guides"] if g.startswith(target + "_")]
        rr = [np.flatnonzero(d["meta"].Guide.to_numpy() == g) for g in ids]
        group_ix = d["group_names"].get_indexer(ids)
        z, adjusted, sigma, membership, nmembers, names, slope = target_scores(d, target)
        draws = sample_indices(list(map(len, rr)), seed, ti, n=n, repeats=repeats)
        for p, name in enumerate(names):
            tables["membership"].append(pd.DataFrame(dict(target=target, programme=name,
                gene=d["genes"][membership[:, p] > 0], n_members=nmembers[p], sigma=sigma[p],
                slope_per_log2_UMI=slope[p])))
        for variant, scores in (("original", z), ("depth_residual", adjusted)):
            groups = [scores[r] for r in rr]
            means = np.array([g.mean(axis=0) for g in groups])
            vm = np.array([g.var(axis=0, ddof=1) / len(g) for g in groups])
            baseline = scores[d["eva"]].mean(axis=0)
            con_mean = scores[d["con"]].mean(axis=0)
            ctrl_vm = scores[d["eva"]].var(axis=0, ddof=1) / len(d["eva"])
            vectors = means - baseline
            pair_draws, delta_draws, same_draws = sample_summary(groups, con_mean, baseline, draws)
            norms = np.linalg.norm(vectors, axis=1)
            noise = np.sqrt((vm + ctrl_vm).sum(axis=1))
            snr = np.sqrt(np.maximum(norms**2 - noise**2, 0)) / noise
            for i, guide in enumerate(ids):
                labels = dict(target=target, Guide=guide, guide=f"g{i+1}", variant=variant)
                tables["guide_vectors"].append(pd.DataFrame({**labels, "programme": names,
                    "z": vectors[i], "z_construction": means[i] - con_mean,
                    "conditional_se": np.sqrt(vm[i] + ctrl_vm), "sigma_original": sigma}))
                weights = np.full(4, -1/3)
                weights[i] = 1
                difference, se = contrast(weights, means, vm)
                tables["guide_vs_others"].append(pd.DataFrame({**labels, "programme": names,
                    "delta": difference, "conditional_se": se}))
                linear = d["linear_target_mean"][group_ix[i], ti]
                ctrl = d["linear_target_mean"][0, ti]
                tables["guide_summary"].append({**labels, "n_cells": len(rr[i]),
                    "median_UMI": float(d["meta"].total_counts.iloc[rr[i]].median()),
                    "target_log2_ratio": float(np.log2(linear / ctrl)) if linear > 0 else np.nan,
                    "target_detected": d["detect"][group_ix[i], d["genes"].get_loc(target)],
                    "norm": norms[i], "noise_norm_conditional": noise[i], "snr_clipped_descriptive": snr[i],
                    "low_snr_warning": bool(snr[i] < 1),
                    "same_n120_vs_ref60_mean": same_draws[i].mean(),
                    "same_n120_vs_ref60_q05": np.quantile(same_draws[i], .05),
                    "same_n120_vs_ref60_q95": np.quantile(same_draws[i], .95)})
                if variant == "original":
                    norm_checks.append(dict(Guide=guide, raw_norm=np.linalg.norm(means[i] - con_mean)))
            for i, j in combinations(range(4), 2):
                labels = dict(target=target, guide_a=f"g{i+1}", guide_b=f"g{j+1}",
                    Guide_a=ids[i], Guide_b=ids[j], variant=variant)
                delta = means[i] - means[j]
                tables["pairwise_contrasts"].append(pd.DataFrame({**labels, "programme": names,
                    "delta": delta, "conditional_se": np.sqrt(vm[i] + vm[j]),
                    "n120_sign_agreement": np.mean(np.sign(delta_draws[i, j]) == np.sign(delta), axis=0)}))
                sam = pair_draws[i, j]
                tables["pair_summary"].append({**labels, "cosine_full": cosine_distance(vectors[i], vectors[j]),
                    "rmse_delta_full": np.sqrt(np.mean(delta**2)), "norm_a": norms[i], "norm_b": norms[j],
                    "snr_a": snr[i], "snr_b": snr[j], "low_snr_warning": bool(min(snr[i], snr[j]) < 1),
                    "cosine_n120_mean": sam.mean(), "cosine_n120_q05": np.quantile(sam, .05),
                    "cosine_n120_q95": np.quantile(sam, .95),
                    "delta_direction_to_full_mean": np.mean([1 - cosine_distance(v, delta) for v in delta_draws[i, j]])})
            if target in CASES:
                left, right = CASES[target]
                weights = np.zeros(4) if right is not None else np.full(4, -1/3)
                weights[left] = 1
                if right is not None:
                    weights[right] = -1
                case = f"{target}_g{left+1}_vs_" + (f"g{right+1}" if right is not None else "others")
                delta, se = contrast(weights, means, vm)
                gene_delta = weights @ d["mean"][group_ix]
                if variant == "depth_residual":
                    gene_delta -= (weights @ d["group_x"][group_ix]) * d["beta"]
                case_labels = dict(target=target, case=case, variant=variant)
                others = [right] if right is not None else [j for j in range(4) if j != left]
                case_draws = np.mean([delta_draws[min(left, j), max(left, j)] * (1 if left < j else -1)
                                      for j in others], axis=0)
                cp = pd.DataFrame({**case_labels, "programme": names, "delta": delta,
                    "conditional_se": se, "n_members": nmembers,
                    "n120_sign_agreement": np.mean(np.sign(case_draws) == np.sign(delta), axis=0),
                    "n120_sampling_q05": np.quantile(case_draws, .05, axis=0),
                    "n120_sampling_q95": np.quantile(case_draws, .95, axis=0),
                    "rank_abs_delta": pd.Series(abs(delta)).rank(ascending=False, method="min")})
                tables["case_programmes"].append(cp)
                for p, name in enumerate(names):
                    ix = np.flatnonzero(membership[:, p])
                    contribution = gene_delta[ix] / nmembers[p] / sigma[p]
                    additive_errors.append(abs(contribution.sum() - delta[p]))
                    tables["case_gene_contributions"].append(pd.DataFrame({**case_labels,
                        "programme": name, "gene": d["genes"][ix], "delta_log1p": gene_delta[ix],
                        "contribution_control_SD": contribution,
                        "rank_abs_contribution": pd.Series(abs(contribution)).rank(ascending=False, method="min"),
                        "control_detected": d["control_detect"][ix]}))
                universe = (d["control_detect"] >= .05) & (d["genes"] != target)
                rs = regulon_scores(gene_delta[universe], d["genes"][universe], network)
                for key, val in case_labels.items():
                    rs[key] = val
                tables["regulon_coherence"].append(rs)
        print(f"{target}: 4 guides, {len(names)} programmes, 6 pairs, both variants", flush=True)
    result = {name: (pd.concat(values, ignore_index=True) if isinstance(values[0], pd.DataFrame)
                    else pd.DataFrame(values)) for name, values in tables.items()}
    result["control_gene_expression"] = pd.DataFrame(dict(gene=d["genes"],
        mean_log1p=d["control_mean"], fraction_detected=d["control_detect"], depth_slope=d["beta"]))
    result["control_pools"] = d["meta"].loc[d["meta"].is_control, ["cell", "Guide"]].assign(pool=d["pool"][d["meta"].is_control])
    result["legacy_norm_check"] = pd.DataFrame(norm_checks)
    audit = dict(cells=len(d["meta"]), genes=len(d["genes"]), panel_guides=len(d["guides"]),
        pool_sizes={name: int((d["pool"] == name).sum()) for name in ("calibration", "construction", "evaluation")},
        max_gene_contribution_additivity_error=float(max(additive_errors)),
        control_split="notebook01.5: SeedSequence([20260908, control-guide ordinal]); array_split thirds",
        main_baseline="evaluation controls; construction baseline also saved",
        sampling_baseline="n120 pair vectors use construction controls; same-guide 60-cell references use evaluation controls",
        intervals="conditional cell sampling within one capture; not independent cultures or causal intervals",
        low_snr_rule="descriptive warning only: clipped sqrt(norm^2-noise^2)/noise < 1; not a detection test",
        regulon_method="signed mean and direct ULM equation, no decoupler package or inferential p-values",
        cases="previously inspected CTBP1-g4/PDHA1-g3-vs-g4/COTL1-g2; explicitly post hoc")
    assert audit["max_gene_contribution_additivity_error"] < 2e-5
    assert len(result["guide_vectors"]) == 64 * 50 * 2
    assert len(result["pair_summary"]) == 16 * 6 * 2
    return result, audit
