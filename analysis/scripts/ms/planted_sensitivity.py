"""Mixscale series, the planted sensitivity of protocol §7.5 (descriptive; for ms09's reading of F5 / N2x).

The real eligible units, **one pairing permutation per stratum** (which randomises which spacer of a gene aligns with
which across strata — it need not remove every apparent recurrence), then planted recurrent residuals:

* per planted gene one fixed vector r in the programmes common to all its strata, drawn **orthogonal to the joint
  span of its strata's gene-response directions** where that span leaves room (otherwise a fixed random vector, with
  its projection on each stratum's direction printed);
* **sparse**: one guide of a random 25 % of genes; **widespread**: every guide of every gene, each its own vector;
* r is a raw addition to that guide's mean in all its strata, so the population private residual is r for it and
  -w r for the others (w their share of the sibling pool);
* **one amplitude per planted vector**: norm lambda x the median, over all (stratum, guide) of that gene's eligible
  units, of the whitened noise length of a guide mean, sqrt(P_common / n_g); lambda in {0, 0.5, 1, 2}, lambda = 0 the
  baseline (shared by both recipes, computed once);
* every axis and statistic is re-estimated; 200 simulations, B = 1,000 null draws inside each.

Reported: the planted residual magnitudes, the usable pairs, the share of **gene**-simulations in which T2d's
intersection-union p reaches 0.05 (a per-gene rejection frequency, **not** the power of the panel test, which this
script never forms; consultation 111, point 6), and separately the recovery of planted genes after F5's BH procedure
over the complete family of genes with >= 8 strata.

    MS_WORKERS=4 python scripts/ms/planted_sensitivity.py [--simulations 200] [--limit 0]
"""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ogfg import ms_recurrence as rec
from ogfg import ms_strata as ms
from ogfg.manifest import sha256_file
from ogfg.run_record import RunRecord, save_csv, verify_manifest, write_json

PROTOCOL = "docs/protocol/mixscale-series-v1.md"
CONFIG = "config/mixscale_series_v1.yml"
DECISION = "docs/decisions/100-mixscale-series-protocol.md"
AUDIT = "results/runs/20261023T142046Z_ms_audit"
SOURCES = ["scripts/ms/planted_sensitivity.py", "src/ogfg/ms_recurrence.py", "src/ogfg/ms_strata.py",
           "src/ogfg/run_record.py", "src/ogfg/manifest.py", PROTOCOL, CONFIG, DECISION]
SEED, TAG = 20260908, 9950
LAMBDAS = (0.0, 0.5, 1.0, 2.0)
DRAWS_B, SPARSE_SHARE, MIN_STRATA_F5 = 1000, 0.25, 8
TASKS, STATE = {}, {}


def orthogonal_vector(directions, dimension, rng):
    """A unit vector orthogonal to the joint span of `directions` where the span leaves room, else a random one."""
    basis = np.vstack(directions) if directions else np.empty((0, dimension))
    if len(basis):
        q, _ = np.linalg.qr(basis.T)                      # columns span the joint span
        rank = int(np.linalg.matrix_rank(basis))
        q = q[:, :rank]
    else:
        q, rank = np.empty((dimension, 0)), 0
    for _ in range(20):
        v = rng.normal(size=dimension)
        if rank:
            v = v - q @ (q.T @ v)
        norm = np.linalg.norm(v)
        if norm > 1e-9 and rank < dimension:
            return v / norm, True
    v = rng.normal(size=dimension)
    return v / np.linalg.norm(v), False                   # no room left: a fixed random vector, projections printed


def plant(gene, lam, recipe, simulation):
    """One gene in one simulation: permute guides per stratum, plant, re-estimate T2d."""
    task = TASKS[gene]
    units, programmes = task["units"], task["programmes"]
    keys = sorted(units)
    common = sorted(set.intersection(*(set(programmes[k]) for k in keys)))
    index = {k: np.array([list(programmes[k]).index(p) for p in common]) for k in keys}
    rng = np.random.default_rng(np.random.SeedSequence([SEED, TAG, task["gene_global"], simulation,
                                                        int(lam * 10), 0 if recipe == "sparse" else 1]))
    permuted = {}
    for k in keys:
        order = STATE["permutation"][(simulation, k)]     # one pairing permutation per stratum, shared by all genes
        u = units[k]
        permuted[k] = rec.unit_from_means(u["means"][order], u["counts"][order], u["c"], u["cov"])
    planted_guides, info = {}, {}
    if lam > 0:
        directions = [permuted[k]["d"][index[k]] for k in keys]
        noise = float(np.median([np.sqrt(len(common) / n) for k in keys for n in permuted[k]["counts"]]))
        amplitude = lam * noise
        chosen = [int(rng.integers(3))] if recipe == "sparse" else [0, 1, 2]
        # one fixed vector per planted guide: a vector shared by all three guides would cancel in the private
        # residual (p_g = guide mean - pooled sibling mean), so "widespread" gives each guide its own (§7.5)
        vectors, orthogonal = [], True
        for g in chosen:
            r, ok = orthogonal_vector(directions, len(common), rng)
            planted_guides[g] = amplitude * r
            vectors.append(r)
            orthogonal = orthogonal and ok
        info = dict(amplitude=amplitude, orthogonal=bool(orthogonal), common=len(common),
                    projections=[float(max(abs(d @ r) for r in vectors)) for d in directions])
        for k in keys:
            means = permuted[k]["means"].copy()
            for g, vector in planted_guides.items():
                means[g, index[k]] += vector
            permuted[k] = rec.unit_from_means(means, permuted[k]["counts"], permuted[k]["c"], permuted[k]["cov"])
    res = rec.gene_test(permuted, programmes, rng, draws=DRAWS_B)
    t2d = res["T2d"]
    p = rec.permutation_p(t2d["obs"], t2d["null"]) if np.isfinite(t2d["obs"]) else np.nan
    p_flip = rec.permutation_p(t2d["obs"], t2d["null_flip"]) if "null_flip" in t2d and np.isfinite(t2d["obs"]) else np.nan
    return dict(gene=gene, simulation=simulation, lam=lam, recipe=recipe, strata=len(keys), pairs=t2d["pairs"],
                obs=t2d["obs"], p=p, p_flip=p_flip, p_iut=max(p, p_flip) if np.isfinite(p) and np.isfinite(p_flip) else np.nan,
                planted=bool(planted_guides), planted_guides=len(planted_guides), **info)


def save_external(path, frame):
    """A large table to Lustre through node-local disk (ms05's workaround for the Errno 14 gzip failure on Lustre);
    the per-gene table of 200 simulations is ~11 MB, above the 5 MB limit for tracked outputs (run
    20261024T042426Z_ms_planted_sensitivity failed on exactly that, after computing)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR", "/tmp")) as tmp:
        local = Path(tmp) / path.name
        save_csv(local, frame)
        shutil.copyfile(local, path)
        if path.stat().st_size != local.stat().st_size or sha256_file(path) != sha256_file(local):
            raise OSError(f"copy to {path} differs from the local file")
    path.with_name(path.name + ".sha256").write_text(f"{sha256_file(path)}  {path.name}\n")


def work(job):
    gene, lam, recipe, simulation = job
    return plant(gene, lam, recipe, simulation)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--simulations", type=int, default=200)
    cli.add_argument("--limit", type=int, default=0, help="smoke test: only the first N genes (step *_smoke)")
    cli.add_argument("--lambdas", type=float, nargs="*", default=None)
    args = cli.parse_args()
    lambdas = tuple(args.lambdas) if args.lambdas else LAMBDAS
    workers = int(os.environ.get("MS_WORKERS", "1"))
    prep = sorted(p.parent for p in ROOT.glob("results/runs/*_ms_classw_prepare/manifest.json")
                  if json.loads(p.read_text())["status"] == "completed")[-1]
    record = verify_manifest(prep / "manifest.json")
    cache = ROOT / record["cache_dir"]
    index = pd.read_csv(prep / "units_index.csv")
    all_targets = sorted(pd.read_csv(ROOT / AUDIT / "genes.csv").target)
    gene_global = {g: i for i, g in enumerate(all_targets)}
    inputs = [str((prep / "manifest.json").relative_to(ROOT)), str((prep / "units_index.csv").relative_to(ROOT)),
              f"{AUDIT}/genes.csv"] + [p for p in record["outputs"] if p.startswith(record["cache_dir"])]
    with RunRecord("ms_planted_sensitivity" + ("_smoke" if args.limit else ""), inputs, SOURCES,
                   dict(simulations=args.simulations, lambdas=list(lambdas), draws_B=DRAWS_B,
                        sparse_share=SPARSE_SHARE, min_strata_f5=MIN_STRATA_F5, seed_tag=TAG, workers=workers,
                        limit=args.limit or None), seconds=8 * 3600) as run:
        t0 = time.time()
        by_gene = {}
        for (line, pathway), idx in index.groupby(["line", "pathway"]):
            z = np.load(cache / f"{line}_{pathway}.npz", allow_pickle=False)
            key = ms.LINES.index(line) * 5 + ms.PATHWAYS.index(pathway)
            for (k, target), g in idx.groupby(["unit", "target"]):
                names = z[f"u{k}_primary_programmes"]
                unit = rec.unit_from_sums(z[f"u{k}_primary_sums"], z[f"u{k}_counts"], z[f"u{k}_primary_c"],
                                          z[f"u{k}_primary_cov_nt"])
                entry = by_gene.setdefault(target, dict(units={}, programmes={}))
                entry["units"][key], entry["programmes"][key] = unit, names
        for gene, entry in by_gene.items():
            if len(entry["units"]) >= 2:
                TASKS[gene] = dict(entry, gene_global=gene_global[gene])
        if args.limit:
            for gene in sorted(TASKS)[args.limit:]:
                del TASKS[gene]
        strata_keys = sorted({k for t in TASKS.values() for k in t["units"]})
        STATE["permutation"] = {}
        for s in range(args.simulations):
            rng = np.random.default_rng(np.random.SeedSequence([SEED, TAG, 777, s]))
            for k in strata_keys:
                STATE["permutation"][(s, k)] = rng.permutation(3)
        sparse_genes = {}
        for s in range(args.simulations):
            rng = np.random.default_rng(np.random.SeedSequence([SEED, TAG, 888, s]))
            genes = sorted(TASKS)
            chosen = rng.choice(len(genes), max(1, int(round(SPARSE_SHARE * len(genes)))), replace=False)
            sparse_genes[s] = {genes[i] for i in chosen}
        print(f"{len(TASKS)} genes with >= 2 strata, {len(strata_keys)} strata, {args.simulations} simulations"
              + (" (smoke)" if args.limit else ""), flush=True)
        jobs = []
        for s in range(args.simulations):
            for lam in lambdas:
                if lam == 0:
                    jobs += [(g, 0.0, "baseline", s) for g in sorted(TASKS)]
                    continue
                jobs += [(g, lam, "widespread", s) for g in sorted(TASKS)]
                jobs += [(g, lam, "sparse", s) for g in sorted(TASKS) if g in sparse_genes[s]]
        print(f"{len(jobs):,} gene-simulations", flush=True)
        rows = []
        with mp.get_context("fork").Pool(workers) as pool:
            for n, out in enumerate(pool.imap_unordered(work, jobs, chunksize=8), 1):
                rows.append(out)
                if n % 2000 == 0:
                    print(f"{n:,} of {len(jobs):,} ({time.time() - t0:.0f} s)", flush=True)
        table = pd.DataFrame(rows)
        external = ROOT / "data/processed/mixscale_ms09" / run.dir.name / "planted_genes.csv.gz"
        save_external(external, table)
        by_gene = (table.assign(reject=table.p_iut <= 0.05)
                   .groupby(["gene", "strata", "lam", "recipe"], as_index=False)
                   .agg(simulations=("simulation", "nunique"), usable=("p_iut", "count"),
                        reject_rate_per_gene=("reject", "mean"), median_obs=("obs", "median"),
                        median_pairs=("pairs", "median")))
        save_csv(run.dir / "planted_by_gene.csv", by_gene)       # the tracked aggregate over simulations

        def bh_q(p):
            order = np.argsort(p)
            m = len(p)
            q = np.empty(m)
            q[order] = np.minimum(np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1], 1)
            return q

        # F5's family is every gene with >= MIN_STRATA_F5 strata, planted or not. In the sparse recipe only the planted
        # genes are simulated, so the unplanted members of the family are taken from the baseline rows of the SAME
        # simulation: same pairing permutation, no planting, hence exactly the data a sparse-unplanted gene would have
        # (consultation 111, point 7; the earlier version ran BH over the planted genes alone).
        baseline = table[table.recipe == "baseline"].set_index(["simulation", "gene"])
        summary = []
        for (lam, recipe), g in table.groupby(["lam", "recipe"]):
            usable = g[np.isfinite(g.p_iut)]
            rate = float((usable.p_iut <= 0.05).mean()) if len(usable) else np.nan
            planted = usable[usable.planted]
            recovered, family_sizes = [], []
            for s, sim in usable.groupby("simulation"):
                if recipe == "sparse":
                    missing = baseline.loc[s].drop(index=sim.gene, errors="ignore").reset_index()
                    missing["simulation"] = s
                    sim = pd.concat([sim, missing], ignore_index=True)
                sim = sim[(sim.strata >= MIN_STRATA_F5) & np.isfinite(sim.p_iut)]
                if not len(sim) or not sim.planted.any():
                    continue
                sim = sim.assign(q=bh_q(sim.p_iut.to_numpy()))
                family_sizes.append(len(sim))
                recovered.append(float((sim.q[sim.planted] <= 0.05).mean()))
            summary.append(dict(lam=lam, recipe=recipe, gene_simulations=int(len(g)), usable=int(len(usable)),
                                median_pairs=float(usable.pairs.median()) if len(usable) else np.nan,
                                median_amplitude=float(planted.amplitude.median()) if len(planted) else np.nan,
                                orthogonal_share=float(planted.orthogonal.mean()) if len(planted) else np.nan,
                                t2d_reject_rate_per_gene=rate,     # the share of GENE-simulations, not panel power
                                f5_recovery=float(np.mean(recovered)) if recovered else np.nan,
                                f5_family=float(np.mean(family_sizes)) if family_sizes else np.nan,
                                f5_simulations=len(recovered)))
        frame = pd.DataFrame(summary)
        save_csv(run.dir / "planted_summary.csv", frame)
        write_json(run.dir / "planted_summary.json", json.loads(frame.to_json(orient="records")))
        print(frame.to_string(index=False), flush=True)
        run.finish(dict(rows=int(len(table)), seconds=time.time() - t0), [str(external.relative_to(ROOT))])


if __name__ == "__main__":
    main()
