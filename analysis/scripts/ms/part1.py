"""Mixscale series, Class M Part 1 (protocol mixscale-series-v1 §3, §6; ms01 overview, ms06 Tests 1-2, bridge B1).

For every stratum admitted at a budget (B120 = 60 + 120 primary; B60 = 60 + 60 secondary), every available unit:
`same`, `other`, E (G = 3, seeds keyed to guide numbers), notebook 01.5's closed form per guide, in three variants
(primary; depth-adjusted, secondary; S- without the stratum's stimulus programmes, descriptive); per guide the target
knockdown (notebook 13 B2 estimator, descriptive here), the stimulus-programme share, the replicate-2 offset; per
unavailable unit with >= 30 cells per guide the closed-form signal (selection check); the authors' score, descriptive.
Then Tests 1-2 and the joint verdict per arm and budget (notebook 13 §9). **Bridge B1** first: K562 INS / TNFA and the
five HT29 strata must reproduce notebook 13's run `20261018T180003Z_external_measure` (units, guides: 1e-10; verdicts:
exact) before any other stratum is measured; a failure stops the run.

    python scripts/ms/part1.py
"""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ogfg import external as ex
from ogfg import ms_strata as ms
from ogfg import mx_capture as cap
from ogfg.mx_measure import guide_number_of, part1_measure_numbered
from ogfg.io import load_yaml, read_gmt
from ogfg.run_record import RunRecord, save_csv, verify_manifest, write_json

GMT = "data/raw/msigdb/h.all.v2025.1.Hs.symbols.gmt"
PROTOCOL = "docs/protocol/mixscale-series-v1.md"
CONFIG = "config/mixscale_series_v1.yml"
DECISION = "docs/decisions/100-mixscale-series-protocol.md"
NB13 = "results/runs/20261018T180003Z_external_measure"
NB13_STRATA = [("K562", "INS"), ("K562", "TNFA")] + [("HT29", p) for p in ms.PATHWAYS]
STIMULUS = {"IFNB": ("HALLMARK_INTERFERON_ALPHA_RESPONSE", "HALLMARK_INTERFERON_GAMMA_RESPONSE"),
            "IFNG": ("HALLMARK_INTERFERON_ALPHA_RESPONSE", "HALLMARK_INTERFERON_GAMMA_RESPONSE"),
            "TNFA": ("HALLMARK_TNFA_SIGNALING_VIA_NFKB", "HALLMARK_INFLAMMATORY_RESPONSE"),
            "TGFB": ("HALLMARK_TGF_BETA_SIGNALING",),
            "INS": ("HALLMARK_PI3K_AKT_MTOR_SIGNALING", "HALLMARK_MTORC1_SIGNALING")}
VARIANTS = {"primary": dict(depth_adjust=False, drop=False), "depth-adjusted": dict(depth_adjust=True, drop=False),
            "stimulus-dropped": dict(depth_adjust=False, drop=True)}
SEED, N_BOOT, MIN_DETECTION = 20260908, 2000, 0.10
SOURCES = ["scripts/ms/part1.py", "src/ogfg/ms_strata.py", "src/ogfg/mx_capture.py", "src/ogfg/mx_measure.py",
           "src/ogfg/external.py", "src/ogfg/alt_representation.py", "src/ogfg/depth_adjust.py", "src/ogfg/io.py",
           "src/ogfg/run_record.py", "src/ogfg/manifest.py", PROTOCOL, CONFIG, DECISION]


def latest_audit():
    runs = sorted(ROOT.glob("results/runs/*_ms_audit/manifest.json"))
    done = [r for r in runs if json.loads(r.read_text())["status"] == "completed"]
    if not done:
        raise RuntimeError("no completed ms_audit run")
    return done[-1].parent


def knockdown(meta, X, symbols, rep, target, number, d):
    """Notebook 13 B2: log2 guide / calibration-NT mean target CP10k; bootstrap of guide and NT cells (2,000)."""
    rows = []
    if target not in symbols:
        return [dict(Guide=g, informative=False, note="target not a gene of the object") for g in d["ids"]]
    counts = np.asarray(X[:, symbols.get_loc(target)].toarray()).ravel()
    cp10k = 1e4 * counts / meta.total_counts.to_numpy()
    baseline = cp10k[rep["cal"]]
    detected_ctrl = float((counts[rep["cal"]] > 0).mean())
    for g, r in zip(d["ids"], d["rows"]):
        boot = ex.knockdown_vs_control(cp10k[r], baseline, N_BOOT, np.random.default_rng(
            np.random.SeedSequence([SEED, number, guide_number_of(g) + 1, 1601])))
        rows.append(dict(Guide=g, cells=len(r), detected=float((counts[r] > 0).mean()), detected_ctrl=detected_ctrl,
                         informative=detected_ctrl >= MIN_DETECTION, kd=boot["log2"], kd_low=boot["ci_low"],
                         kd_high=boot["ci_high"], se_guide=boot["se_guide"], se_total=boot["se_total"],
                         reduced=bool(boot["log2"] + 2 * boot["se_total"] < 0)))
    return rows


def measure_stratum(line, pathway, budgets, hallmark, audit_units):
    folder = ROOT / ms.export_dir(line, pathway)
    meta0 = ms.read_cells(folder)
    targets_all = sorted(set(meta0.target[~meta0.is_control]))
    meta, symbols, X, _ = ms.load_stratum(folder, hallmark, extra_genes=targets_all)
    rep = cap.representation(meta, symbols, X, hallmark)
    nt_rep2 = float(meta.Batch_info[meta.is_control].eq("Rep2").mean())
    units = ms.units(meta)
    au = audit_units.set_index("target")
    part1, guides, kd, selection, mix = [], [], [], [], []
    for row in units.itertuples():
        number = int(au.loc[row.target, "gene_number"])
        ids = sorted(meta.loc[meta.target == row.target, "Guide"].unique())
        numbers = [guide_number_of(g) for g in ids]
        for budget in budgets:
            n_ref, n_main = ms.BUDGETS[budget]
            if not getattr(row, f"available_{budget}"):
                part1.append(dict(line=line, pathway=pathway, target=row.target, budget=budget, available=False,
                                  n_guides=row.n_guides, smallest=row.smallest))
                continue
            for variant, how in VARIANTS.items():
                z, names = cap.scores(rep, symbols, row.target, meta, depth_adjust=how["depth_adjust"],
                                      drop=STIMULUS[pathway] if how["drop"] else ())
                d = cap.unit(meta, z, names, rep, row.target, ids)
                p1 = part1_measure_numbered(d, number, numbers, n_main, n_ref)
                cal_trace = np.asarray(z[rep["cal"]], dtype=np.float64).var(axis=0, ddof=1).sum()
                cf = ex.closed_form(d["groups"], d["build"], z[rep["con"]], z[rep["eva"]], calibration_trace=cal_trace,
                                    n_main=n_main, n_ref=n_ref)
                names_l = list(names)
                stim = [names_l.index(s) for s in STIMULUS[pathway] if s in names_l]
                observed = np.vstack([g.mean(axis=0) - d["build"] for g in d["groups"]])
                share = [float((o[stim] ** 2).sum() / (o ** 2).sum()) if stim else np.nan for o in observed]
                rep2 = [float(meta.Batch_info.iloc[r].eq("Rep2").mean()) - nt_rep2 for r in d["rows"]]
                part1.append(dict(line=line, pathway=pathway, target=row.target, budget=budget, available=True,
                                  variant=variant, n_guides=3, smallest=row.smallest, programmes=len(names),
                                  same=p1["same"], other=p1["other"], E=p1["E"]))
                guides.append(cf.assign(Guide=d["ids"], same_observed=p1["same_guides"], line=line, pathway=pathway,
                                        target=row.target, budget=budget, variant=variant, stimulus_share=share,
                                        replicate2_minus_nt=rep2))
        if row.n_guides == 3 and row.smallest >= 30:
            z, names = cap.scores(rep, symbols, row.target, meta)
            d = cap.unit(meta, z, names, rep, row.target, ids)
            cf = ex.closed_form(d["groups"], d["build"], z[rep["con"]], z[rep["eva"]])
            selection.append(dict(line=line, pathway=pathway, target=row.target, available_B120=bool(row.available_B120),
                                  smallest=row.smallest, signal_median=float(cf.signal.median()),
                                  signal_max=float(cf.signal.max())))
            kd += [dict(line=line, pathway=pathway, target=row.target, **k)
                   for k in knockdown(meta, X, symbols, rep, row.target, number, d)]
            scores = [meta.mixscale_score.iloc[r].to_numpy() for r in d["rows"]]
            constant = bool(np.allclose(np.concatenate(scores), scores[0][0]))
            kw = np.nan if constant else float(stats.kruskal(*scores).pvalue)
            mix += [dict(line=line, pathway=pathway, target=row.target, Guide=g, mean_score=float(s.mean()),
                         constant_score=constant, kruskal_p=kw) for g, s in zip(d["ids"], scores)]
    return part1, guides, kd, selection, mix


def verdicts_for(part1, guides, arms, budget):
    out = {}
    for line, strata in arms.items():
        if not strata:
            continue
        sel = part1.loc[(part1.line == line) & part1.pathway.isin(strata) & (part1.budget == budget)]
        all_units = int(sel.drop_duplicates(["pathway", "target"]).shape[0])
        res = {}
        for variant in VARIANTS:
            u = sel.loc[sel.available.astype(bool) & (sel.variant == variant)]
            g = guides.loc[(guides.line == line) & guides.pathway.isin(strata) & (guides.budget == budget)
                           & (guides.variant == variant)]
            res[variant] = dict(test1=ex.test1(u.same, all_units=all_units),
                                test2=ex.test2(g.same_predicted, g.same_observed),
                                per_stratum={p: dict(test1=ex.test1(u.loc[u.pathway == p, "same"], min_units=1),
                                                     test2=ex.test2(g.loc[g.pathway == p, "same_predicted"],
                                                                    g.loc[g.pathway == p, "same_observed"]))
                                             for p in strata})
        pv = (res["primary"]["test1"]["verdict"], res["primary"]["test2"]["verdict"])
        av = (res["depth-adjusted"]["test1"]["verdict"], res["depth-adjusted"]["test2"]["verdict"])
        res.update(test1=ex.read_pair(pv[0], av[0]), test2=ex.read_pair(pv[1], av[1]), law=ex.law_verdict(pv, av),
                   strata=list(strata))
        out[line] = res
    return out


def bridge_b1(part1, guides):
    """Notebook 13's K562 / HT29 numbers at B120, both variants: units to 1e-10, guides to 1e-10."""
    ref_u = pd.read_csv(ROOT / NB13 / "units.csv")
    ref_g = pd.read_csv(ROOT / NB13 / "guides.csv")
    mine_u = part1.loc[(part1.budget == "B120") & part1.available.astype(bool) & part1.variant.isin(["primary", "depth-adjusted"])]
    m = ref_u.loc[ref_u.available.astype(bool)].merge(mine_u, on=["line", "pathway", "target", "variant"],
                                                     suffixes=("_ref", ""), validate="one_to_one")
    unit_err = float(np.max(np.abs(m[["same", "other", "E"]].to_numpy() - m[["same_ref", "other_ref", "E_ref"]].to_numpy())))
    mine_g = guides.loc[(guides.budget == "B120") & guides.variant.isin(["primary", "depth-adjusted"])]
    mg = ref_g.merge(mine_g, on=["line", "pathway", "target", "variant", "Guide"], suffixes=("_ref", ""),
                     validate="one_to_one")
    guide_err = float(np.max(np.abs(mg[["same_predicted", "same_observed"]].to_numpy()
                                    - mg[["same_predicted_ref", "same_observed_ref"]].to_numpy())))
    counts = dict(units_ref=int(ref_u.available.astype(bool).sum()), units_matched=len(m), guides_ref=len(ref_g),
                  guides_matched=len(mg))
    passed = (unit_err <= 1e-10 and guide_err <= 1e-10 and counts["units_ref"] == counts["units_matched"]
              and counts["guides_ref"] == counts["guides_matched"])
    return dict(unit_max_error=unit_err, guide_max_error=guide_err, **counts, passed=bool(passed))


def main():
    cfg = load_yaml(ROOT / CONFIG)
    hallmark = {k: set(v) for k, v in read_gmt(ROOT / GMT).items()}
    audit = latest_audit()
    verify_manifest(audit / "manifest.json")
    verify_manifest(ROOT / NB13 / "manifest.json")
    strata = pd.read_csv(audit / "strata.csv")
    audit_units = pd.read_csv(audit / "units.csv")
    admitted = {b: [(r.line, r.pathway) for r in strata.itertuples() if getattr(r, f"admitted_{b}")] for b in ms.BUDGETS}
    order = NB13_STRATA + sorted(set(admitted["B60"]) - set(NB13_STRATA))
    inputs = [str((audit / "manifest.json").relative_to(ROOT)), f"{NB13}/manifest.json", f"{NB13}/units.csv",
              f"{NB13}/guides.csv", f"{NB13}/verdicts.json", GMT]
    inputs += [str(ms.export_dir(l, p) / f) for l, p in order for f in ms.EXPORT_FILES]
    with RunRecord("ms_part1", inputs, SOURCES, dict(audit_run=audit.name, admitted=admitted, budgets=ms.BUDGETS,
                                                     variants=list(VARIANTS)), seconds=4 * 3600) as run:
        audit_hash = json.loads((audit / "manifest.json").read_text())["inputs_before"]
        for p in inputs:
            if p in audit_hash and run.record["inputs_before"][p] != audit_hash[p]:
                raise ValueError(f"export changed since the audit: {p}")
        parts = {k: [] for k in ("part1", "guides", "kd", "selection", "mix")}
        b1 = None
        for i, (line, pathway) in enumerate(order):
            budgets = [b for b in ms.BUDGETS if (line, pathway) in admitted[b]]
            print(f"{line} {pathway} {budgets}", flush=True)
            out = measure_stratum(line, pathway, budgets, hallmark,
                                  audit_units.loc[(audit_units.line == line) & (audit_units.pathway == pathway)])
            for k, v in zip(parts, out):
                parts[k] += v
            if i == len(NB13_STRATA) - 1:                 # bridge B1 before any new stratum
                p1 = pd.DataFrame(parts["part1"])
                g = pd.concat(parts["guides"], ignore_index=True)
                b1 = bridge_b1(p1, g)
                write_json(run.dir / "bridge_b1.json", b1)
                print("B1", b1, flush=True)
                if not b1["passed"]:
                    raise RuntimeError(f"bridge B1 failed: {b1}")
        part1 = pd.DataFrame(parts["part1"])
        guides = pd.concat(parts["guides"], ignore_index=True)
        arms = {b: {l: [p for (ll, p) in admitted[b] if ll == l] for l in ms.LINES} for b in ms.BUDGETS}
        verdicts = {b: verdicts_for(part1, guides, arms[b], b) for b in ms.BUDGETS}
        nb13 = json.loads((ROOT / NB13 / "verdicts.json").read_text())
        b1["verdicts_equal"] = {l: dict(test1=verdicts["B120"][l]["test1"] == nb13[l]["test1"],
                                        test2=verdicts["B120"][l]["test2"] == nb13[l]["test2"],
                                        law=verdicts["B120"][l]["law"] == nb13[l]["law"]) for l in ("K562", "HT29")}
        if not all(all(v.values()) for v in b1["verdicts_equal"].values()):
            raise RuntimeError(f"bridge B1 verdicts differ from notebook 13: {b1['verdicts_equal']}")
        write_json(run.dir / "bridge_b1.json", b1)
        for name, frame in dict(units=part1, guides=guides, knockdown=pd.DataFrame(parts["kd"]),
                                selection=pd.DataFrame(parts["selection"]), mixscale=pd.DataFrame(parts["mix"])).items():
            save_csv(run.dir / f"{name}.csv", frame)
        write_json(run.dir / "verdicts.json", verdicts)
        run.finish(dict(bridge_b1_passed=True, laws={b: {l: v["law"] for l, v in verdicts[b].items()} for b in verdicts}))


if __name__ == "__main__":
    main()
