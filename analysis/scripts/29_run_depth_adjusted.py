"""Protocol depth-adjusted-transfer-v1: model check, transfer and modality comparison on the depth residual.

Run inside an active Slurm allocation from the project root:
    python scripts/29_run_depth_adjusted.py --workers 4
One run directory with a manifest. The unadjusted path must reproduce notebook 01, panel_v1, guide_transfer_v1 and
modality_transfer_v1, and the adjusted part 1 must reproduce notebook 01.5, before any adjusted table is written.
"""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
from datetime import datetime, timezone
import gc
import importlib.metadata
import json
import multiprocessing as mp
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ogfg import alt_representation as ar
from ogfg.common_direction import LABELS, Settings, compare_models, run_target as model_target
from ogfg.depth_adjust import adjusted_pair_data, residualise
from ogfg.guide_transfer import run_target as transfer_target, summaries as transfer_summaries
from ogfg.io import load_cells, load_counts_csc, load_genes, load_yaml, read_gmt
from ogfg.manifest import git_info, sha256_file
from ogfg.modality_transfer import prepare_pair, run_pair, summarize as modality_summarize

G = {}          # state shared with the forked workers
VARIANTS = ("unadjusted", "adjusted")


def write_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")
    tmp.replace(path)


# ---------------------------------------------------------------- CRISPRi, 16 targets
def prepare_crispri(spec):
    """Frozen Hallmark scores (the path of `common_direction.prepare_data`), unadjusted and depth-residualised."""
    source = ROOT / spec["crispri"]["interim"]
    metadata = load_cells(source)
    genes = load_genes(source)["gene"]
    cohort = load_yaml(ROOT / "config/cohort.yml")["genes"]
    panel = sorted(cohort)
    for target in panel:
        observed = metadata.loc[metadata.target == target].groupby("Guide").size().to_dict()
        assert observed == {g["guide_id"]: g["cells_published"] for g in cohort[target]["guides"]}
    pool_all = ar.control_pools(metadata, spec["seed"])
    selected = (metadata.is_control | metadata.target.isin(panel)).to_numpy()
    meta = metadata.loc[selected].reset_index(drop=True)
    pool = pool_all.loc[selected].reset_index(drop=True)
    cal, con, eva = [np.flatnonzero(pool == p) for p in ("calibration", "construction", "evaluation")]
    counts = load_counts_csc(source)
    X = counts[:, selected].T.tocsr()
    del counts
    totals = meta.total_counts.to_numpy()
    assert np.array_equal(np.asarray(X.sum(axis=1)).ravel(), totals)
    hallmark = {p: set(m) for p, m in read_gmt(ROOT / spec["crispri"]["gmt"]).items()}
    gene_indices = np.flatnonzero(genes.isin(set.union(*hallmark.values()) | set(panel)))
    symbols = pd.Index(genes.iloc[gene_indices])
    X = X[:, gene_indices]
    usable = ar.measurable(X, cal, spec["detection_fraction"])
    Y = ar.log_normalise(X, totals)
    del X
    M, names = ar.membership_matrix(hallmark, symbols, usable)
    log2_umi = np.log2(totals.astype(np.float64))
    data, slopes, features = {}, [], {}
    for target in panel:
        z, mask = ar.set_scores(Y, M, symbols.get_loc(target), cal, spec["programme_min_genes"])
        retained = np.asarray(names)[mask]
        z_adj, slope, centre = residualise(z, log2_umi, cal)
        data[("unadjusted", target)] = ar.target_dict(target, panel, meta, z, retained, cal, con, eva)
        data[("adjusted", target)] = ar.target_dict(target, panel, meta, z_adj, retained, cal, con, eva)
        slopes.extend(dict(target=target, programme=p, slope=s, centre_log2_umi=centre) for p, s in zip(retained, slope))
        if target in spec["independent_check_targets"]:
            features[target] = dict(z=z, z_adj=z_adj, names=retained)
    audit = dict(source_cells=len(metadata), selected_cells=len(meta), genes=len(genes), hallmark_target_genes=len(symbols),
                 measurable=int(usable.sum()), calibration=len(cal), construction=len(con), evaluation=len(eva))
    G.update(data=data, panel=panel, meta_cells=meta.cell.to_numpy(), features=features,
             pools=dict(calibration=meta.cell.to_numpy()[cal]))
    return audit, pd.DataFrame(slopes)


def run_crispri(task):
    variant, target = task
    t0 = time.monotonic()
    d, cfg, spec = G["data"][(variant, target)], G["cfg"], G["spec"]
    p1 = ar.part1_measure(d, d["target_index"], n_main=spec["part1"]["construction"], n_ref=spec["part1"]["reference"],
                          repeats=spec["part1"]["repeats"])
    tables, orders = model_target(d, cfg)
    comparison, summary = compare_models(tables["observed_summary"], tables["simulations"], tables["model_status"])
    with tempfile.TemporaryDirectory(prefix=f"depth_{variant}_{target}_") as tmp:
        folder = Path(tmp)
        tables["cell_index"].to_csv(folder / "cell_index.csv", index=False)
        tables["observed_partitions"].to_csv(folder / "observed_partitions.csv", index=False)
        np.savez(folder / "split_orders.npz", **orders)
        transfer = transfer_target(d, cfg, folder)
    partitions = transfer["partitions"].assign(target=target)
    heldout, target_split, tsummary = transfer_summaries(partitions)
    C = float(((d["eval"] - d["build"]) ** 2).mean())
    out = {"part1": pd.DataFrame([dict(target=target, features=len(d["names"]), same=p1["same"], other=p1["other"], E=p1["E"])]),
           "comparison": comparison, "model_summary": summary, "transfer_target_split": target_split,
           "transfer_summary": tsummary, "transfer_heldout_split": heldout,
           "decomposition": transfer["decomposition"].assign(target=target),
           "combination_summary": transfer["combination_summary"].assign(target=target),
           "panel_bridge": transfer["panel_bridge"].assign(target=target),
           "control_offset": pd.DataFrame([dict(target=target, C=C)])}
    out = {k: v.assign(variant=variant) for k, v in out.items()}
    return out, dict(part="CRISPRi", variant=variant, target=target, seconds=time.monotonic() - t0)


# ---------------------------------------------------------------- CRISPRi / CRISPRko, 12 targets
def prepare_modality(mspec):
    data, tables, audit = prepare_pair(ROOT, mspec)
    out, slopes = {}, []
    for m, modality in enumerate(mspec["modalities"]):
        meta = load_cells(ROOT / mspec["interim"][modality])
        log2_umi = np.log2(meta.total_counts.to_numpy().astype(np.float64))
        pools = tables["control_pools"].query("modality == @modality")
        roles = np.full(len(meta), "perturbation", dtype=object)
        roles[pools.source_row.to_numpy()] = pools.role.to_numpy()
        for target in mspec["targets"]:
            d = data[(modality, target)]
            same, _ = adjusted_pair_data(d, log2_umi, roles, adjust=False)
            for a, b in zip(same["groups"], d["groups"]):
                assert np.array_equal(a, b), f"reconstruction {modality}/{target}"
            for key in ("cal", "build", "eval"):
                assert np.array_equal(same[key], d[key]), f"reconstruction {modality}/{target}/{key}"
            adjusted, slope = adjusted_pair_data(d, log2_umi, roles)
            out[("unadjusted", modality, target)] = d
            out[("adjusted", modality, target)] = adjusted
            slopes.extend(dict(modality=modality, target=target, programme=p, slope=s) for p, s in zip(d["names"], slope))
    G.update(mdata=out, mspec=mspec)
    return audit, pd.DataFrame(slopes)


def run_modality(task):
    variant, modality, target = task
    t0 = time.monotonic()
    result, _ = run_pair(G["mdata"][(variant, modality, target)], G["mspec"])
    out = {}
    for name, table in result.items():
        table.insert(0, "target", target)
        table.insert(0, "modality", modality)
        out[name] = table.assign(variant=variant)
    return out, dict(part="modality", variant=f"{variant}:{modality}", target=target, seconds=time.monotonic() - t0)


# ---------------------------------------------------------------- independent check
def independent_features(spec, target):
    """Adjusted CRISPRi programme scores of the calibration controls and the target's cells, recomputed directly from
    the binary CSC with dense float64 arithmetic and closed-form least squares (no project scoring code)."""
    source = ROOT / spec["crispri"]["interim"]
    cells = pd.read_csv(source / "cells.csv")
    genes = pd.read_csv(source / "genes_all.csv")["gene"].to_numpy()
    p = np.fromfile(source / "counts_csc_p.float64.bin", dtype=np.float64).astype(np.int64)
    i = np.memmap(source / "counts_csc_i.int32.bin", dtype=np.int32, mode="r")
    x = np.memmap(source / "counts_csc_x.int32.bin", dtype=np.int32, mode="r")
    control = cells.Guide.str.contains("CONTROL").to_numpy()
    calibration = []
    for k, guide in enumerate(sorted(cells.Guide[control].unique())):
        members = np.flatnonzero(cells.Guide.to_numpy() == guide)
        order = np.random.default_rng(np.random.SeedSequence([spec["seed"], k])).permutation(members)
        calibration.extend(np.array_split(order, 3)[0])
    calibration = np.sort(np.array(calibration))
    guide_cells = np.flatnonzero(cells.target.astype(str).to_numpy() == target)
    columns = np.r_[calibration, guide_cells]
    hallmark = {}
    for line in (ROOT / spec["crispri"]["gmt"]).read_text().splitlines():
        name, _, *members = line.split("\t")
        hallmark[name] = set(members)
    universe = set.union(*hallmark.values()) | set(load_yaml(ROOT / "config/cohort.yml")["genes"])
    gene_rows = np.flatnonzero(np.isin(genes, sorted(universe)))
    where = np.full(len(genes), -1)
    where[gene_rows] = np.arange(len(gene_rows))
    dense = np.zeros((len(columns), len(gene_rows)))
    totals = np.zeros(len(columns))
    for r, c in enumerate(columns):
        rows, values = i[p[c]:p[c + 1]], x[p[c]:p[c + 1]].astype(np.float64)
        totals[r] = values.sum()
        keep = where[rows] >= 0
        dense[r, where[rows[keep]]] = values[keep]
    n_cal = len(calibration)
    measurable = (dense[:n_cal] > 0).mean(axis=0) >= spec["detection_fraction"]
    y = np.log1p(10_000 * dense / totals[:, None])
    symbols = genes[gene_rows]
    names, columns_z = [], []
    for programme in sorted(hallmark):
        member = measurable & np.isin(symbols, sorted(hallmark[programme])) & (symbols != target)
        if member.sum() < spec["programme_min_genes"]:
            continue
        score = y[:, member].mean(axis=1)
        sd = score[:n_cal].std(ddof=1)
        if sd > 0:
            names.append(programme)
            columns_z.append(score / sd)
    z = np.column_stack(columns_z)
    u = np.log2(totals)
    centred = u - u[:n_cal].mean()
    zc = z[:n_cal] - z[:n_cal].mean(axis=0)
    slope = (centred[:n_cal, None] * zc).sum(axis=0) / (centred[:n_cal] ** 2).sum()
    return cells.cell.to_numpy()[columns], np.array(names), z, z - np.outer(centred, slope)


def independent_check(spec):
    rows = []
    for target, saved in G["features"].items():
        cell_ids, names, z, z_adj = independent_features(spec, target)
        assert list(names) == list(saved["names"]), f"programme set differs: {target}"
        position = pd.Index(G["meta_cells"]).get_indexer(cell_ids)
        assert (position >= 0).all()
        for label, mine, theirs in [("unadjusted", z, saved["z"]), ("adjusted", z_adj, saved["z_adj"])]:
            rows.append(dict(target=target, variant=label, cells=len(cell_ids), programmes=len(names),
                             max_abs_difference=float(np.abs(mine - np.asarray(theirs, dtype=np.float64)[position]).max()),
                             tolerance=spec["tolerances"]["independent"]))
    frame = pd.DataFrame(rows)
    frame["passed"] = frame.max_abs_difference <= frame.tolerance
    return frame


# ---------------------------------------------------------------- bridges and derived tables
def max_difference(new, old, keys, columns):
    merged = old.merge(new, on=keys, suffixes=("_old", ""), how="left", validate="one_to_one")
    assert len(merged) == len(old) and merged[columns].notna().any(axis=None)
    return max(float(np.nanmax(np.abs(merged[c].to_numpy(float) - merged[c + "_old"].to_numpy(float)))) for c in columns)


def bridges(results, spec):
    tol = spec["tolerances"]
    unadj = {k: v.loc[v.variant == "unadjusted"].drop(columns="variant") for k, v in results.items() if "variant" in v}
    adj = {k: v.loc[v.variant == "adjusted"].drop(columns="variant") for k, v in results.items() if "variant" in v}
    checks = []
    old = pd.read_csv(ROOT / spec["bridge"]["part1"])
    for metric in ("same", "other", "E"):
        checks.append(dict(check=f"unadjusted part 1 {metric} = notebook 01", tolerance=tol["part1"],
                           max_abs_difference=max_difference(unadj["part1"], old[["target", metric]], ["target"], [metric])))
    old = pd.read_csv(ROOT / spec["bridge"]["model"])
    key = ["target", "split", "scenario"]
    assert (old.set_index(key).status == unadj["comparison"].set_index(key).loc[old.set_index(key).index, "status"]).all()
    numeric = [c for c in old.columns if c not in key and c != "status" and pd.api.types.is_numeric_dtype(old[c])]
    checks.append(dict(check="unadjusted model comparison = panel_v1", tolerance=tol["exact"],
                       max_abs_difference=max_difference(unadj["comparison"], old, key, numeric)))
    old = pd.read_csv(ROOT / spec["bridge"]["transfer"])
    key = [c for c in ["target", "k", "level", "heldout"] if c in old.columns]
    numeric = [c for c in old.columns if c.endswith(("_median", "_min", "_max", "_splits"))]
    new = unadj["transfer_summary"].copy()
    old["heldout"], new["heldout"] = old.heldout.fillna("-"), new.heldout.fillna("-")
    checks.append(dict(check="unadjusted transfer summary = guide_transfer_v1", tolerance=tol["exact"],
                       max_abs_difference=max_difference(new, old, ["target", "k", "level", "heldout"], numeric)))
    old = pd.read_csv(ROOT / spec["bridge"]["decomposition"])
    checks.append(dict(check="unadjusted decomposition = guide_transfer_v1", tolerance=tol["exact"],
                       max_abs_difference=max_difference(unadj["decomposition"], old, ["target", "split", "heldout", "k", "sources"],
                                                         ["mean_mismatch", "source_sampling", "reference_sampling", "expected_mse"])))
    old = pd.read_csv(ROOT / spec["bridge"]["modality"])
    new = unadj["modality_summary"].copy()
    old["heldout"], new["heldout"] = old.heldout.fillna("-"), new.heldout.fillna("-")
    numeric = [c for c in old.columns if c.endswith(("_mean", "_min", "_max", "_batches"))]
    checks.append(dict(check="unadjusted modality summary = modality_transfer_v1", tolerance=tol["exact"],
                       max_abs_difference=max_difference(new, old, ["modality", "target", "k", "level", "heldout"], numeric)))
    old = pd.read_csv(ROOT / spec["bridge"]["modality_decomposition"])
    checks.append(dict(check="unadjusted modality decomposition = modality_transfer_v1", tolerance=tol["exact"],
                       max_abs_difference=max_difference(unadj["modality_decomposition"], old,
                                                         ["modality", "target", "heldout", "k", "sources"],
                                                         ["mean_mismatch", "source_sampling", "reference_sampling", "expected_mse"])))
    old = pd.read_csv(ROOT / spec["bridge"]["depth_part1"]).rename(columns={"same_adj": "same_new", "E_adj": "E_new"})
    new = adj["part1"].rename(columns={"same": "same_new", "E": "E_new"})
    for metric in ("same_new", "E_new"):
        checks.append(dict(check=f"adjusted part 1 {metric[:-4]} = notebook 01.5 depth_adjusted_panel", tolerance=tol["part1"],
                           max_abs_difference=max_difference(new, old[["target", metric]], ["target"], [metric])))
    frame = pd.DataFrame(checks)
    frame["passed"] = frame.max_abs_difference <= frame.tolerance
    return frame


def derived(results, spec):
    """Per-variant tables the protocol names: envelope, mismatch share, averaging identity, dominant guide, verdicts."""
    v = spec["verdicts"]
    tables = {"envelope": [], "mismatch_share": [], "averaging_identity": [], "dominant_guide": [], "verdicts": []}
    for variant in VARIANTS:
        comp = results["comparison"].query("variant == @variant")
        env = ar.envelope(comp).reset_index()
        tables["envelope"].append(env.assign(variant=variant))
        dec = results["decomposition"].query("variant == @variant")
        parts = ["mean_mismatch", "expected_mse"]
        per_split = dec.groupby(["target", "split", "k"])[parts].mean()
        share = (per_split.xs(1, level="k").mean_mismatch / per_split.xs(1, level="k").expected_mse).groupby("target").median()
        held = dec.query("k == 1").groupby(["target", "heldout", "split"])[parts].mean()
        held_share = (held.mean_mismatch / held.expected_mse).groupby(["target", "heldout"]).median()
        tables["mismatch_share"].append(pd.concat([share.rename("mismatch_share_k1").reset_index().assign(level="target", heldout="-"),
                                                   held_share.rename("mismatch_share_k1").reset_index().assign(level="heldout")])
                                        .assign(variant=variant))
        D = per_split.mean_mismatch.unstack("k")
        C = results["control_offset"].query("variant == @variant").set_index("target").C
        Ct = D.index.get_level_values("target").map(C).to_numpy()
        tables["averaging_identity"].append(pd.DataFrame([dict(
            variant=variant, target_splits=len(D),
            max_error_k3=float(np.abs(D[3] - (2 / 3 * (D[1] - Ct) + Ct)).max()),
            max_error_k2=float(np.abs(D[2] - (3 / 4 * (D[1] - Ct) + Ct)).max()),
            ratio_k3_k1_min=float((D[3] / D[1]).min()), ratio_k3_k1_max=float((D[3] / D[1]).max()))]))
        rows = []
        for target, t in dec.query("k == 1").groupby("target"):
            # part-2 definition: a ratio of medians over splits, then the maximum over guides
            ratios = {}
            for guide in LABELS:
                involved = (t.heldout == guide) | (t.sources == guide)
                numerator = t.loc[involved].groupby("split").mean_mismatch.mean().median()
                denominator = t.loc[~involved].groupby("split").mean_mismatch.mean().median()
                ratios[guide] = numerator / denominator if denominator > 0 else np.nan
            best = max(ratios, key=ratios.get) if np.isfinite(list(ratios.values())).all() else None
            rows.append(dict(target=target, dominant_guide=best or "unavailable",
                             ratio=ratios[best] if best else np.nan, variant=variant))
        dominant = pd.DataFrame(rows).set_index("target")
        tables["dominant_guide"].append(dominant.reset_index())
        part1 = results["part1"].query("variant == @variant").set_index("target")
        tsum = results["transfer_summary"].query("variant == @variant and level == 'target' and k == 3").set_index("target")
        tsum2 = results["transfer_summary"].query("variant == @variant and level == 'target' and k == 2").set_index("target")
        ownn = comp.query("scenario == 'original_norms'")
        own = ownn.assign(above=ownn.observed_E > ownn.E_q95,
                          within=ownn.observed_E.between(ownn.E_q05, ownn.E_q95),
                          below=ownn.observed_E < ownn.E_q05).groupby("target")[["above", "within", "below"]].sum()
        e = env.set_index("target")
        complete = e.available_splits == 20
        for target in part1.index:
            rows_v = dict(variant=variant, target=target, same=part1.loc[target, "same"], E=part1.loc[target, "E"],
                          V1=bool(part1.loc[target, "same"] > v["precision_limited_same"]),
                          envelope=int(e.loc[target, "above_every_split_range"]),
                          same_gap_median=e.loc[target, "same_gap_median"],
                          available_splits=int(e.loc[target, "available_splits"]),
                          above_own_range=int(own.loc[target, "above"]), within_own_range=int(own.loc[target, "within"]),
                          below_own_range=int(own.loc[target, "below"]),
                          delta_cosine_k3_median=tsum.loc[target, "delta_cosine_median"],
                          delta_cosine_k3_negative_splits=int(tsum.loc[target, "delta_cosine_negative_splits"]),
                          delta_cosine_k2_median=tsum2.loc[target, "delta_cosine_median"],
                          delta_cosine_k2_negative_splits=int(tsum2.loc[target, "delta_cosine_negative_splits"]),
                          dominant_guide=dominant.loc[target, "dominant_guide"], dominant_ratio=dominant.loc[target, "ratio"])
            rows_v["V2"] = (bool(rows_v["envelope"] >= v["envelope_splits"]) if complete.loc[target] else "unavailable")
            rows_v["V2_star"] = ((rows_v["V2"] is True and abs(rows_v["same_gap_median"]) < v["same_gap_abs"])
                                 if complete.loc[target] else "unavailable")
            rows_v["V3"] = bool(rows_v["delta_cosine_k3_negative_splits"] >= v["transfer_splits"])
            rows_v["V3_k2"] = bool(rows_v["delta_cosine_k2_negative_splits"] >= v["transfer_splits"])
            rows_v["no_upper_exceedance"] = (bool(rows_v["above_own_range"] <= v["agreement_above_own_range"])
                                             if complete.loc[target] else "unavailable")
            rows_v["dominant"] = (bool(rows_v["dominant_ratio"] > v["dominant_ratio"])
                                  if np.isfinite(rows_v["dominant_ratio"]) else "unavailable")
            tables["verdicts"].append(pd.DataFrame([rows_v]))
    out = {k: pd.concat(frames, ignore_index=True) for k, frames in tables.items()}
    msum = results["modality_summary"].query("level == 'target' and k == 1")
    k3 = results["modality_summary"].query("level == 'target' and k == 3").set_index(["variant", "modality", "target"])
    mod = msum[["variant", "modality", "target", "excess_cosine_mean", "excess_cosine_min", "excess_cosine_max",
                "same_cosine_mean", "cosine_mean"]].copy()
    mod["delta_cosine_k3_mean"] = k3.loc[list(zip(mod.variant, mod.modality, mod.target)), "delta_cosine_mean"].to_numpy()
    mod["delta_cosine_k3_negative_batches"] = k3.loc[list(zip(mod.variant, mod.modality, mod.target)), "delta_cosine_negative_batches"].to_numpy()
    batches = results["modality_target_batch"].query("k == 1")
    finite = batches.assign(ok=np.isfinite(batches.excess_cosine)).groupby(["variant", "modality", "target"]).ok.sum()
    mod["finite_batches"] = finite.loc[list(zip(mod.variant, mod.modality, mod.target))].to_numpy()
    mod["excess_case"] = np.select([mod.finite_batches < 20, mod.excess_cosine_min > 0, mod.excess_cosine_max < 0],
                                   ["unavailable", "entirely positive", "entirely negative"], "straddles zero")
    out["modality_verdicts"] = mod
    contrast = []
    for (variant, target), t in mod.groupby(["variant", "target"]):
        ko, ci = t.set_index("modality").loc["CRISPRko"], t.set_index("modality").loc["CRISPRi"]
        unavailable = "unavailable" in (ko.excess_case, ci.excess_case)
        contrast.append(dict(variant=variant, target=target, ko_case=ko.excess_case, crispri_case=ci.excess_case,
                             ko_predicate="unavailable" if ko.excess_case == "unavailable" else ko.excess_case == "straddles zero",
                             crispri_exceeds="unavailable" if ci.excess_case == "unavailable" else ci.excess_case == "entirely positive",
                             full_contrast="unavailable" if unavailable else
                             (ko.excess_case == "straddles zero" and ci.excess_case == "entirely positive")))
    out["modality_contrast"] = pd.DataFrame(contrast)
    mdec = results["modality_decomposition"].query("k == 1")
    shares = []
    for keys, level in ((["variant", "modality", "target"], "target"), (["variant", "modality", "target", "heldout"], "heldout")):
        g = mdec.groupby(keys)[["mean_mismatch", "expected_mse"]].mean()
        shares.append((g.mean_mismatch / g.expected_mse).rename("mismatch_share_k1").reset_index().assign(level=level))
    out["modality_mismatch_share"] = pd.concat(shares, ignore_index=True)
    out["modality_mismatch_share"]["heldout"] = out["modality_mismatch_share"]["heldout"].fillna("-")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/depth_adjusted_transfer_v1.yml"))
    parser.add_argument("--workers", type=int, default=None, help="process count (default: the config's); not a protocol parameter")
    args = parser.parse_args()
    job = os.environ.get("SLURM_JOB_ID")
    if not job or "JobState=RUNNING" not in subprocess.check_output(["scontrol", "show", "job", "-o", job], text=True):
        raise RuntimeError("Run inside an active Slurm allocation.")
    spec = load_yaml(ROOT / args.config)
    mspec = load_yaml(ROOT / spec["modality_config"])
    workers = args.workers or spec["workers"]
    started, t0 = datetime.now(timezone.utc), time.monotonic()
    git = git_info()
    sources = [str(args.config), spec["protocol"], spec["matrix_rules"], spec["decision"], spec["modality_config"],
               "scripts/29_run_depth_adjusted.py", "src/ogfg/depth_adjust.py", "src/ogfg/alt_representation.py",
               "src/ogfg/common_direction.py", "src/ogfg/guide_transfer.py", "src/ogfg/modality_transfer.py",
               "src/ogfg/io.py", "tests/test_depth_adjust.py"]
    for relative in sources:
        committed = subprocess.check_output(["git", "show", git["commit"] + ":./" + relative], cwd=ROOT)
        assert committed == (ROOT / relative).read_bytes(), f"Commit source first: {relative}"
    run_id = started.strftime("%Y%m%dT%H%M%SZ") + "_depth_adjusted_transfer_v1"
    out = ROOT / "results/runs" / run_id
    out.mkdir(parents=True)
    inputs = {}
    for interim in (spec["crispri"]["interim"], mspec["interim"]["CRISPRko"]):
        for name in ("cells.csv", "genes_all.csv", "counts_csc_i.int32.bin", "counts_csc_x.int32.bin", "counts_csc_p.float64.bin"):
            relative = f"{interim}/{name}"
            digest = sha256_file(ROOT / relative)
            assert (ROOT / (relative + ".sha256")).read_text().split()[0] == digest, relative
            inputs[relative] = digest
    for relative in [spec["crispri"]["gmt"], "config/cohort.yml", *spec["bridge"].values(), *mspec["coverage"].values(), *sources]:
        inputs[relative] = sha256_file(ROOT / relative)
    record = dict(run_id=run_id, analysis=spec["analysis_id"], status="running", git=git, command=[sys.executable, *sys.argv],
                  parameters=spec, modality_parameters=mspec, inputs=inputs, started_utc=started.isoformat(),
                  environment=dict(python=sys.version, packages={p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scipy", "pyyaml"]},
                                   lock_sha256=sha256_file(ROOT / "envs/lock-2026-09-08.txt")),
                  resources=dict(cluster="MBZUAI", slurm_job_id=job, node=socket.gethostname(), workers=workers,
                                 threads={k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")}),
                  interpretation="Two sensitivity variants (unadjusted, depth-adjusted) of one capture, not bounds; the share "
                                 "removed by the adjustment is not a technical share; split and batch ranges are not "
                                 "biological intervals.")
    write_json(out / "manifest.json", record)
    print(f"RUN {out}; commit {git['commit']}; Slurm {job}", flush=True)
    G["spec"] = spec
    G["cfg"] = Settings(seed=spec["seed"], construction=spec["model"]["construction"], reference=spec["model"]["reference"],
                        repeats=spec["model"]["repeats"], fit_fraction=spec["model"]["fit_fraction"], splits=spec["model"]["splits"],
                        simulations=spec["model"]["simulations"], scenarios=tuple(spec["model"]["scenarios"]),
                        detection_fraction=spec["detection_fraction"], programme_min_genes=spec["programme_min_genes"])
    audit, slopes = prepare_crispri(spec)
    record["data_audit"] = dict(crispri=audit)
    gc.collect()
    print(f"CRISPRi prepared ({time.monotonic() - t0:.0f} s)", flush=True)
    collected, timings = {}, []
    tasks = [(variant, target) for variant in VARIANTS for target in G["panel"]]
    with mp.get_context("fork").Pool(workers) as pool:
        for tables, timing in pool.imap_unordered(run_crispri, tasks):
            for name, frame in tables.items():
                collected.setdefault(name, []).append(frame)
            timings.append(timing)
            print(f"done CRISPRi {timing['variant']} {timing['target']}: {timing['seconds']:.0f} s (elapsed {time.monotonic() - t0:.0f} s)", flush=True)
    G.pop("data")
    gc.collect()
    maudit, mslopes = prepare_modality(mspec)
    record["data_audit"]["modality"] = maudit
    print(f"modality prepared ({time.monotonic() - t0:.0f} s)", flush=True)
    mtasks = [(variant, modality, target) for variant in VARIANTS for modality in mspec["modalities"] for target in mspec["targets"]]
    with mp.get_context("fork").Pool(workers) as pool:
        for tables, timing in pool.imap_unordered(run_modality, mtasks):
            for name, frame in tables.items():
                collected.setdefault("modality_" + name, []).append(frame)
            timings.append(timing)
            print(f"done modality {timing['variant']} {timing['target']}: {timing['seconds']:.0f} s (elapsed {time.monotonic() - t0:.0f} s)", flush=True)
    G.pop("mdata")
    results = {name: pd.concat(frames, ignore_index=True) for name, frames in collected.items()}
    parts = results.pop("modality_partitions")
    for variant in VARIANTS:
        heldout, batches, summary = modality_summarize(parts.loc[parts.variant == variant].drop(columns="variant"))
        for name, frame in (("modality_heldout_batch", heldout), ("modality_target_batch", batches), ("modality_summary", summary)):
            collected.setdefault(name + "_", []).append(frame.assign(variant=variant))
    for name in ("modality_heldout_batch", "modality_target_batch", "modality_summary"):
        results[name] = pd.concat(collected[name + "_"], ignore_index=True)
    del parts
    checks = bridges(results, spec)
    print(checks.to_string(), flush=True)
    checks.to_csv(out / "bridge.csv", index=False)
    independent = independent_check(spec)
    print(independent.to_string(), flush=True)
    independent.to_csv(out / "independent_check.csv", index=False)
    if not (checks.passed.all() and independent.passed.all()):
        record.update(status="failed", error="bridge or independent check failed; no adjusted table written",
                      finished_utc=datetime.now(timezone.utc).isoformat())
        write_json(out / "manifest.json", record)
        raise SystemExit("Bridge failed: adjusted results are not written.")
    results.update(derived(results, spec))
    identity = results["averaging_identity"]
    print(identity.to_string(), flush=True)
    if not (identity[["max_error_k3", "max_error_k2"]] < 1e-12).all(axis=None):
        record.update(status="failed", error="averaging identity failed: a calculation error; no adjusted table written",
                      finished_utc=datetime.now(timezone.utc).isoformat())
        write_json(out / "manifest.json", record)
        raise SystemExit("Averaging identity failed.")
    results["timings"] = pd.DataFrame(timings)
    results["slopes"] = slopes
    results["modality_slopes"] = mslopes
    large = {"transfer_heldout_split", "decomposition", "combination_summary", "modality_combination_summary",
             "modality_decomposition", "modality_heldout_batch", "panel_bridge", "comparison"}
    for name, frame in results.items():
        if name in large:
            frame.to_csv(out / f"{name}.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
        else:
            frame.to_csv(out / f"{name}.csv", index=False)
    # files over 5 MB stay on Lustre (data/processed), recorded as external outputs; nothing over 5 MB enters Git
    external = ROOT / "data/processed" / run_id
    for path in sorted(out.iterdir()):
        if path.is_file() and path.stat().st_size > 5_000_000:
            external.mkdir(parents=True, exist_ok=True)
            path.replace(external / path.name)
    outputs = {}
    for folder in (out, external):
        for path in sorted(folder.iterdir()) if folder.exists() else []:
            if path.is_file() and path.name != "manifest.json" and not path.name.endswith(".sha256"):
                digest = sha256_file(path)
                path.with_name(path.name + ".sha256").write_text(f"{digest}  {path.name}\n")
                outputs[str(path.relative_to(ROOT))] = digest
    record.update(status="completed", outputs=outputs, elapsed_seconds=time.monotonic() - t0,
                  finished_utc=datetime.now(timezone.utc).isoformat())
    assert {s: sha256_file(ROOT / s) for s in inputs} == inputs, "Inputs changed during execution."
    write_json(out / "manifest.json", record)
    (out / "manifest.json.sha256").write_text(f"{sha256_file(out / 'manifest.json')}  manifest.json\n")
    print(f"COMPLETED {run_id} in {time.monotonic() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
