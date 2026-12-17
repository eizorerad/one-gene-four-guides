"""Mixscale series, the Class-W recurrence tests (protocol mixscale-series-v1 §7; ms09-ms11; runs only after the
freeze). Reads the caches of the latest completed `*_ms_classw_prepare` run.

Per gene with >= 2 eligible strata (integrity passed, each guide >= 100 cells): `ms_recurrence.gene_test` over all its
stratum pairs (T1, T2a, T2b, T2c, T2d; pairing and sign-flip nulls, 10,000 draws, whitening by the calibration-NT
covariance) and over its same-line, different-pathway pairs (N3); `triple_test` on the knockdown triples of its
informative strata (N2a-KD). Panel tests: the confirmatory family F4 = {N1: T1, N2a: T2a, N2a-KD, N3: T1 on same-line
pairs} with Holm; N2d (T2d, intersection-union) exploratory; per gene F5 (genes with >= 8 strata; T2d intersection-union
p; BH, BY). Variants (§7.4): primary; depth-adjusted; strata admitted at 60 + 60 only; stimulus programmes dropped;
Rep2 only; Rep1 only; replicate-balanced; unwhitened; whitening by the pooled within-guide covariance; without the
five guide x sublibrary-flagged strata; common membership (every pair rebuilt on the Hallmark members measurable in
both strata, from the gene-level caches of the latest `*_ms_classw_membership` run; `gene_test_pairs`). Seeds (protocol
§3.5): per gene and variant `SeedSequence([SEED, 9500, gene_global, variant index])` for the all-pairs tests, 9501 for
N3, 9502 for the knockdown triple; gene_global = index among all 218 targets (audit `genes.csv`).

    MS_WORKERS=4 python scripts/ms/recurrence.py
"""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import json
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ogfg import ms_recurrence as rec
from ogfg import ms_strata as ms
from ogfg.io import read_gmt
from ogfg.manifest import sha256_file
from ogfg.run_record import RunRecord, save_csv, verify_manifest, write_json

PROTOCOL = "docs/protocol/mixscale-series-v1.md"
CONFIG = "config/mixscale_series_v1.yml"
DECISION = "docs/decisions/100-mixscale-series-protocol.md"
DECISION_102 = "docs/decisions/102-recurrence-depth-reading.md"
AUDIT = "results/runs/20261023T142046Z_ms_audit"
SEED, DRAWS, MIN_REP = 20260908, 10000, {"rep2": 100, "rep1": 60, "balanced": 30}
STIMULUS = {"IFNB": ("HALLMARK_INTERFERON_ALPHA_RESPONSE", "HALLMARK_INTERFERON_GAMMA_RESPONSE"),
            "IFNG": ("HALLMARK_INTERFERON_ALPHA_RESPONSE", "HALLMARK_INTERFERON_GAMMA_RESPONSE"),
            "TNFA": ("HALLMARK_TNFA_SIGNALING_VIA_NFKB", "HALLMARK_INFLAMMATORY_RESPONSE"),
            "TGFB": ("HALLMARK_TGF_BETA_SIGNALING",), "INS": ("HALLMARK_PI3K_AKT_MTOR_SIGNALING", "HALLMARK_MTORC1_SIGNALING")}
VARIANTS = ("primary", "depth", "b60_strata", "stimulus_dropped", "rep2_only", "rep1_only", "replicate_balanced", "unwhitened",
            "within_guide_cov", "without_flagged", "common_membership")
FLAGGED = {("A549", "TGFB"), ("BXPC3", "IFNG"), ("BXPC3", "TNFA"), ("HAP1", "TGFB"), ("HT29", "TGFB")}  # guide x sublibrary
SOURCES = ["scripts/ms/recurrence.py", "src/ogfg/ms_recurrence.py", "src/ogfg/ms_strata.py", "src/ogfg/run_record.py",
           "src/ogfg/manifest.py", PROTOCOL, CONFIG, DECISION, DECISION_102]
TASKS = {}


def clean(x):
    """JSON-safe: NaN / inf -> None, numpy scalars and arrays -> Python."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


GMT = "data/raw/msigdb/h.all.v2025.1.Hs.symbols.gmt"
MEMBERSHIP = {}


def latest(step):
    done = [r.parent for r in sorted(ROOT.glob(f"results/runs/*_{step}/manifest.json"))
            if json.loads(r.read_text())["status"] == "completed"]
    if not done:
        raise RuntimeError(f"no completed {step} run")
    return done[-1]


def common_pair(target, key_s, key_t, hallmark):
    """Two units of one gene on the pair's common membership: per programme, the members measurable (>= 1 % of
    calibration NT) in both strata, target excluded, >= 10 kept; z = score / calibration-NT SD of that score in each
    stratum; the per-cell covariance of those z over calibration NT (OAS) carried for the whitening."""
    out = []
    caches = [MEMBERSHIP[key_s], MEMBERSHIP[key_t]]
    measurable = [set(c["genes"][c["detection_cal"] >= 0.01]) - {target} for c in caches]
    progs = [p for p in sorted(hallmark) if len(hallmark[p] & measurable[0] & measurable[1]) >= 10]
    for c, key in zip(caches, (key_s, key_t)):
        k = c["units"][target]
        pos = {g: i for i, g in enumerate(c["genes"])}
        cols = [np.array([pos[g] for g in sorted(hallmark[p] & measurable[0] & measurable[1])]) for p in progs]
        cal = np.stack([c["y_cal"][:, idx].mean(axis=1, dtype=np.float64) for idx in cols], axis=1)
        sd = cal.std(axis=0, ddof=1)
        if not (np.isfinite(sd).all() and (sd > 0).all()):
            return None
        means = np.stack([c[f"u{k}_means"][:, idx].mean(axis=1) for idx in cols], axis=1) / sd
        con = np.array([c["mean_con"][idx].mean() for idx in cols]) / sd
        out.append(rec.unit_from_means(means, c[f"u{k}_counts"], con, rec.oas_covariance(cal / sd)))
    return tuple(out)


def latest_prepare():
    done = [r.parent for r in sorted(ROOT.glob("results/runs/*_ms_classw_prepare/manifest.json"))
            if json.loads(r.read_text())["status"] == "completed"]
    if not done:
        raise RuntimeError("no completed ms_classw_prepare run")
    return done[-1]


def build_unit(z, k, variant, pathway):
    """One unit from the cache arrays z of its stratum, in a variant; None if the variant is not feasible."""
    rep = "depth" if variant == "depth" else "primary"
    names = z[f"u{k}_{rep}_programmes"]
    sums, c = z[f"u{k}_{rep}_sums"], z[f"u{k}_{rep}_c"]
    cov = z[f"u{k}_{rep}_cov_own"] if variant == "within_guide_cov" else z[f"u{k}_{rep}_cov_nt"]
    counts, counts_rep = z[f"u{k}_counts"], z[f"u{k}_counts_rep"]
    sums_rep, c_rep = z[f"u{k}_{rep}_sums_rep"], z[f"u{k}_{rep}_c_rep"]
    if variant in ("rep2_only", "rep1_only"):
        r = 1 if variant == "rep2_only" else 0
        if (counts_rep[:, r] < MIN_REP[variant.split("_")[0]]).any() or not np.isfinite(c_rep[r]).all():
            return None
        sums, counts, c = sums_rep[:, r], counts_rep[:, r], c_rep[r]
    elif variant == "replicate_balanced":
        if (counts_rep < MIN_REP["balanced"]).any() or not np.isfinite(c_rep).all():
            return None
        means = 0.5 * (sums_rep[:, 0] / counts_rep[:, [0]] + sums_rep[:, 1] / counts_rep[:, [1]])
        sums, c = means * counts[:, None], 0.5 * (c_rep[0] + c_rep[1])
    keep = np.ones(len(names), dtype=bool)
    if variant == "stimulus_dropped":
        keep = ~np.isin(names, STIMULUS[pathway])
    unit = rec.unit_from_sums(sums[:, keep], counts, c[keep], None if variant == "unwhitened" else cov[np.ix_(keep, keep)])
    return unit, names[keep]


def work(gene):
    task = TASKS[gene]
    out = {}
    for variant, (units, progs, lines) in task["variants"].items():
        if len(units) < 2:
            continue
        gene_global = task["gene_global"]
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 9500, gene_global, VARIANTS.index(variant)]))
        if variant == "common_membership":
            pair_units = {pr: u for pr, u in task["common_pairs"].items() if u is not None}
            if not pair_units:
                continue
            res = rec.gene_test_pairs(pair_units, rng, draws=DRAWS)
            out[variant] = dict(all=res, same_line=None, kd=None, strata=len(units))
            continue
        res = rec.gene_test(units, progs, rng, draws=DRAWS)
        same_line = [(a, b) for a in sorted(units) for b in sorted(units) if a < b and lines[a] == lines[b]]
        n3 = rec.gene_test(units, progs, np.random.default_rng(np.random.SeedSequence([SEED, 9501, gene_global,
                           VARIANTS.index(variant)])), draws=DRAWS, pairs=same_line) if same_line else None
        kd = rec.triple_test(task["kd"], np.random.default_rng(np.random.SeedSequence([SEED, 9502, gene_global])),
                             draws=DRAWS) if variant == "primary" else None
        classes = {}
        if variant == "primary":
            # §7.3, descriptive and printed beside N3: same pathway / different line, both different, and the K562-only
            # version (its five strata); own seed tags, so no existing stream changes. A stratum key is line * 5 + pathway.
            for name, tag, keep in (("DLSP", 9503, lambda a, b: lines[a] != lines[b] and a % 5 == b % 5),
                                    ("BD", 9504, lambda a, b: lines[a] != lines[b] and a % 5 != b % 5),
                                    ("K562", 9505, lambda a, b: lines[a] == lines[b] == "K562")):
                chosen = [(a, b) for a in sorted(units) for b in sorted(units) if a < b and keep(a, b)]
                classes[name] = rec.gene_test(units, progs, np.random.default_rng(np.random.SeedSequence(
                    [SEED, tag, gene_global])), draws=DRAWS, pairs=chosen) if chosen else None
        out[variant] = dict(all=res, same_line=n3, kd=kd, strata=len(units), classes=classes)
    return gene, out


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--limit", type=int, default=0,
                     help="smoke test: only the first N genes by name (the step is named *_smoke); adds a parameter, "
                          "changes nothing for a full run")
    args = cli.parse_args()
    workers = int(os.environ.get("MS_WORKERS", "1"))
    prep = latest_prepare()
    record = verify_manifest(prep / "manifest.json")
    cache = ROOT / record["cache_dir"]
    index = pd.read_csv(prep / "units_index.csv")
    strata = pd.read_csv(ROOT / AUDIT / "strata.csv").set_index(["line", "pathway"])
    memb_run = latest("ms_classw_membership")
    memb_rec = json.loads((memb_run / "manifest.json").read_text())
    inputs = [str((prep / "manifest.json").relative_to(ROOT)), str((prep / "units_index.csv").relative_to(ROOT)),
              f"{AUDIT}/strata.csv", f"{AUDIT}/genes.csv", GMT, str((memb_run / "manifest.json").relative_to(ROOT)),
              str((memb_run / "units_index.csv").relative_to(ROOT))] + \
             [p for p in memb_rec["outputs"] if p.startswith(memb_rec["cache_dir"])] + [p for p in record["outputs"] if p.startswith(record["cache_dir"])]
    with RunRecord("ms_recurrence" + ("_smoke" if args.limit else ""), inputs, SOURCES,
                   dict(prepare_run=prep.name, draws=DRAWS, variants=VARIANTS, workers=workers,
                        limit=args.limit or None), seconds=6 * 3600) as run:
        for p in inputs:
            if p in record["outputs"] and run.record["inputs_before"][p] != record["outputs"][p]:
                raise ValueError(f"cache changed since its run: {p}")
        all_targets = sorted(pd.read_csv(ROOT / AUDIT / "genes.csv").target)      # protocol §3.5: all 218 targets
        assert len(all_targets) == 218, len(all_targets)
        gene_global = {g: i for i, g in enumerate(all_targets)}
        units_by_gene = {}
        for (line, pathway), idx in index.groupby(["line", "pathway"]):
            z = np.load(cache / f"{line}_{pathway}.npz", allow_pickle=False)
            key = ms.LINES.index(line) * 5 + ms.PATHWAYS.index(pathway)
            for (k, target), g in idx.groupby(["unit", "target"]):
                g = g.sort_values("guide_number")
                entry = units_by_gene.setdefault(target, dict(variants={v: ({}, {}, {}) for v in VARIANTS}, kd={}))
                for variant in VARIANTS:
                    if variant == "b60_strata" and not bool(strata.loc[(line, pathway), "admitted_B60"]):
                        continue
                    if variant == "without_flagged" and (line, pathway) in FLAGGED:
                        continue
                    built = build_unit(z, k, "primary" if variant in ("b60_strata", "without_flagged") else variant, pathway)
                    if built is None:
                        continue
                    units, progs, lines = entry["variants"][variant]
                    units[key], progs[key], lines[key] = built[0], built[1], line
                if g.kd_informative.all():
                    entry["kd"][key] = g.kd.to_numpy()
        memb = latest("ms_classw_membership")
        mrec = verify_manifest(memb / "manifest.json")
        mindex = pd.read_csv(memb / "units_index.csv")
        for (line, pathway), idx in mindex.groupby(["line", "pathway"]):
            z = np.load(ROOT / mrec["cache_dir"] / f"{line}_{pathway}.npz", allow_pickle=False)
            key = ms.LINES.index(line) * 5 + ms.PATHWAYS.index(pathway)
            MEMBERSHIP[key] = dict({k: z[k] for k in z.files}, units=dict(zip(idx.target, idx.unit)))
        hallmark = {k: set(v) for k, v in read_gmt(ROOT / GMT).items()}
        for gene, entry in units_by_gene.items():
            if len(entry["variants"]["primary"][0]) >= 2:
                keys = sorted(entry["variants"]["primary"][0])
                entry["common_pairs"] = {(a, b): common_pair(gene, a, b, hallmark)
                                         for i, a in enumerate(keys) for b in keys[i + 1:]}
                entry["variants"]["common_membership"] = entry["variants"]["primary"]
                TASKS[gene] = dict(entry, gene_global=gene_global[gene])
        if args.limit:
            for gene in sorted(TASKS)[args.limit:]:
                del TASKS[gene]
        print(f"{len(TASKS)} genes with >= 2 eligible strata" + (" (smoke)" if args.limit else ""), flush=True)
        with mp.get_context("fork").Pool(workers) as pool:
            results = dict(pool.imap_unordered(work, sorted(TASKS)))
        rows, panel = [], {}
        for variant in VARIANTS:
            res = [results[g][variant]["all"] for g in sorted(results) if variant in results[g]]
            n3 = [results[g][variant]["same_line"] for g in sorted(results)
                  if variant in results[g] and results[g][variant]["same_line"] is not None]
            entry = {stat: rec.panel_test(res, stat) for stat in rec.STATISTICS}
            entry["N3_T1"] = rec.panel_test(n3, "T1") if n3 else dict(genes=0, p=np.nan)
            entry["N3_T2d"] = rec.panel_test(n3, "T2d") if n3 else dict(genes=0, p=np.nan)
            entry["N3_T2a"] = rec.panel_test(n3, "T2a") if n3 else dict(genes=0, p=np.nan)
            if variant == "primary":
                kd = [dict(T=results[g]["primary"]["kd"]) for g in sorted(results) if results[g]["primary"]["kd"]["pairs"]]
                entry["N2a_KD"] = rec.panel_test(kd, "T") if kd else dict(genes=0, p=np.nan)
                for name in ("DLSP", "BD", "K562"):
                    sets = [results[g]["primary"]["classes"][name] for g in sorted(results)
                            if results[g]["primary"]["classes"].get(name) is not None]
                    for stat in ("T1", "T2a", "T2d"):
                        entry[f"{name}_{stat}"] = rec.panel_test(sets, stat) if sets else dict(genes=0, p=np.nan)
            panel[variant] = entry
            for g in sorted(results):
                if variant not in results[g]:
                    continue
                r = results[g][variant]
                row = dict(variant=variant, target=g, strata=r["strata"])
                for stat in rec.STATISTICS:
                    x = r["all"][stat]
                    row[f"{stat}_obs"], row[f"{stat}_pairs"] = x["obs"], x["pairs"]
                    row[f"{stat}_p"] = rec.permutation_p(x["obs"], x["null"])
                    if "null_flip" in x:
                        row[f"{stat}_p_flip"] = rec.permutation_p(x["obs"], x["null_flip"])
                        row[f"{stat}_p_iut"] = max(row[f"{stat}_p"], row[f"{stat}_p_flip"])
                rows.append(row)
        genes_table = pd.DataFrame(rows)
        # confirmatory family F4 (primary variant): Holm over N1, N2a, N2a-KD, N3
        prim = panel["primary"]
        f4 = rec.f4_holm({"N1": prim["T1"], "N2a": prim["T2a"], "N2a_KD": prim["N2a_KD"], "N3": prim["N3_T1"]})
        holm = {k: v["p_holm"] for k, v in f4.items()}
        # decision 102 (reporting amendment): the depth-adjusted counterpart of F4, a descriptive Holm over the same four
        # tests; N2a-KD's knockdown triples do not depend on the programme representation, so its p is the primary's
        dep = panel["depth"]
        primary_tests = {"N1": prim["T1"], "N2a": prim["T2a"], "N2a_KD": prim["N2a_KD"], "N3": prim["N3_T1"]}
        counterpart = {"N1": dep["T1"], "N2a": dep["T2a"], "N2a_KD": prim["N2a_KD"], "N3": dep["N3_T1"]}
        f4_depth = rec.f4_holm(counterpart)
        for k, e in counterpart.items():
            f4_depth[k]["available"] = bool(e.get("genes", 0)) and bool(np.isfinite(e.get("p_iut", np.nan)))
            f4_depth[k]["genes"], f4[k]["genes"] = e.get("genes", 0), primary_tests[k].get("genes", 0)
        depth_reading = rec.depth_reading(f4, f4_depth)
        # F5 (exploratory): genes with >= 8 strata, T2d intersection-union p, BH and BY
        f5 = genes_table[(genes_table.variant == "primary") & (genes_table.strata >= 8)].copy()
        if len(f5):
            p = f5.T2d_p_iut.fillna(1.0).to_numpy()
            m = len(p)
            o = np.argsort(p)
            bh = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
            cm = (1.0 / np.arange(1, m + 1)).sum()
            f5.loc[f5.index[o], "q_bh"] = np.minimum(bh, 1)
            f5.loc[f5.index[o], "q_by"] = np.minimum(bh * cm, 1)
        if len(f5):                                                  # decision 102: the depth-adjusted p beside, descriptive
            dep_p = genes_table[genes_table.variant == "depth"].set_index("target").T2d_p_iut
            f5["T2d_p_iut_depth"] = f5.target.map(dep_p)
        save_csv(run.dir / "genes.csv", genes_table)
        save_csv(run.dir / "f5_genes.csv", f5)
        write_json(run.dir / "panel.json", clean(dict(panel=panel, f4_raw=f4, f4_holm=holm, f4_depth=f4_depth,
                                                      depth_reading=depth_reading, genes=len(results))))
        print(json.dumps(dict(f4_raw=f4, f4_holm=holm, depth_reading=depth_reading, n2d=prim["T2d"]), indent=1,
                         default=float), flush=True)
        run.finish(clean(dict(f4_holm=holm, depth_reading={k: v["category"] for k, v in depth_reading.items()})))


if __name__ == "__main__":
    main()
