"""Mixscale series, stage 0a: the audit of the 30 strata (agent/mixscale/TASK.md §5), before any response vector.

Reads the six-line exports of the five pathway objects (the latest completed `*_ms_convert_<pathway>` run of each; the
export files are inputs of this run, hashed before and after, and the before-hashes must equal the conversion
manifests' output hashes) and writes, per stratum: cells, guides, NT pools and the gate at 60 + 120 and 60 + 60, depth,
the replicate structure, gating import integrity (notebook 13 §5, plus recomputed CSC column sums), measurable genes
(>= 1 % of calibration NT, all genes; gene-level counts saved), the Hallmark mapping, a zero-SD check of the programme
scores of calibration NT cells, each target's own transcript detection in calibration NT and its target-excluded
programme count; per unit and guide: cells (also per replicate and per sublibrary), availability at both budgets with
and without the 40 % fitting reserve; across strata: the guide -> spacer map (publisher workbook / Dolcetto Set A, run
`20261018T212948Z_dolcetto_spread_v1`, joins validated), recurrence of every spacer and gene in other strata, and the
genes shared with the sibling's capture and with our cohort. Consultation 100 shaped the checks.

No guide-minus-control contrast, no programme score of a perturbed cell, no `same`: the expression quantities read
are per-cell totals and detection counts, and programme scores of calibration NT cells only (for the zero-SD check).
The authors' Mixscale score is outcome-derived (its default-one rule follows their DE analysis): it is recorded
descriptively and selects nothing.

    python scripts/ms/audit.py
"""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ogfg import alt_representation as ar
from ogfg import ms_strata as ms
from ogfg.external import gene_number
from ogfg.io import load_yaml, read_gmt
from ogfg.manifest import sha256_file
from ogfg.run_record import RunRecord, save_csv, verify_manifest, write_json

GMT = "data/raw/msigdb/h.all.v2025.1.Hs.symbols.gmt"
SPREAD = "results/runs/20261018T212948Z_dolcetto_spread_v1"
SIBLING_AUDIT = "results/runs/20261023T101215Z_mx_audit"
CONTRACT = "docs/protocol/snapshots/mixscale-task-d16c13f.md"
PAPER_TARGETS = {"IFNB": 61, "IFNG": 59, "INS": 44, "TGFB": 52, "TNFA": 55}
MIN_DETECTION = 0.10                       # a target's transcript is informative for knockdown (notebook 13 B2)
RESERVE = 0.4                              # fitting reserve of the common-direction model and the transfer (K562)
CELL_LEVELS = (60, 100, 120, 180, 300)     # per-guide cell counts tabulated for every spacer and gene
SOURCES = ["scripts/ms/audit.py", "src/ogfg/ms_strata.py", "src/ogfg/alt_representation.py", "src/ogfg/eccite.py",
           "src/ogfg/external.py", "src/ogfg/io.py", "src/ogfg/run_record.py", "src/ogfg/manifest.py", CONTRACT]


def conversion_runs():
    """The latest completed ms_convert run per pathway: its manifest (hash-checked) and the export files' hashes."""
    runs, exports = {}, {}
    for pathway in ms.PATHWAYS:
        found = sorted(ROOT.glob(f"results/runs/*_ms_convert_{pathway}/manifest.json"))
        done = [r for r in found if json.loads(r.read_text())["status"] == "completed"]
        if not done:
            raise RuntimeError(f"no completed ms_convert run for {pathway}")
        path = done[-1]
        record = json.loads(path.read_text())
        if sha256_file(path) != path.with_name("manifest.json.sha256").read_text().split()[0]:
            raise ValueError(f"manifest hash mismatch: {path}")
        if sorted(record["parameters"]["lines"]) != sorted(ms.LINES):
            raise RuntimeError(f"{path}: not a six-line export")
        runs[pathway] = str(path.relative_to(ROOT))
        for line in ms.LINES:
            for name in ms.EXPORT_FILES:
                p = str(ms.export_dir(line, pathway) / name)
                exports[p] = record["outputs"][p]
    return runs, exports


def stratum(line, pathway, hallmark, cohort, object_targets):
    folder = ROOT / ms.export_dir(line, pathway)
    meta = ms.read_cells(folder)
    genes = pd.read_csv(folder / "genes_all.csv")["gene"].astype(str)
    symbols = pd.Index(genes)
    nt = meta.is_control.to_numpy()
    rep2 = meta.Batch_info.eq("Rep2").to_numpy()
    integ = ms.integrity(folder, meta, genes, line)
    # recomputed column sums of the CSC against the exported totals (and the Hallmark subset for the zero-SD check)
    try:
        meta_l, hsym, X, _ = ms.load_stratum(folder, hallmark)
        integ["column_sums_equal_totals"] = True
    except ValueError:
        integ["column_sums_equal_totals"] = False
        X = None
    integ.update(ms.cross_replicate_duplicates(meta))
    integ["passed"] = bool(integ["passed"] and integ["column_sums_equal_totals"] and integ["cross_replicate_passed"])
    integ["within_authors_filter"] = bool(((meta.nFeature_RNA >= 500) & (meta["percent.mito"] <= 20)).all())
    pool = ms.pools(meta)
    sizes = {k: len(v) for k, v in pool.items()}
    gate = ms.gate(sizes)
    for name in ms.BUDGETS:                # import integrity is gating (notebook 13 §5): a failed stratum is not admitted
        gate[f"pool_rule_{name}"] = gate[f"admitted_{name}"]
        gate[f"admitted_{name}"] = bool(gate[f"admitted_{name}"] and integ["passed"])
        gate[f"pool_needed_int_{name}"] = int(math.ceil(gate[f"pool_needed_{name}"]))
    cal = pool["calibration"]
    detected = ms.detection_counts(folder, cal, len(genes))
    usable = detected / len(cal) >= 0.01
    # NT guide x pool x replicate
    label = pd.Series("perturbation", index=meta.index)
    for name, rows in pool.items():
        label.iloc[rows] = name
    nt_pool = (meta.loc[nt].assign(pool=label[nt]).groupby(["Guide", "pool", "Batch_info"]).size().rename("cells")
               .reset_index().assign(line=line, pathway=pathway))
    # guides: cells, per replicate (zero-filled), per sublibrary
    guides = ms.guide_table(meta)
    tg = meta.loc[~meta.is_control]
    by_rep = tg.groupby(["Guide", "Batch_info"]).size().unstack(fill_value=0).reindex(columns=["Rep1", "Rep2"],
                                                                                        fill_value=0)
    guides = guides.merge(by_rep.rename(columns={"Rep1": "cells_rep1", "Rep2": "cells_rep2"}), left_on="Guide",
                          right_index=True, how="left", validate="one_to_one")
    nt_rep2_share = float(rep2[nt].mean())
    guides["rep2_share_minus_nt"] = guides.cells_rep2 / guides.cells - nt_rep2_share
    guides["median_umi"] = guides.Guide.map(tg.groupby("Guide").total_counts.median())
    guides["assessment_after_reserve"] = guides.cells - np.floor(RESERVE * guides.cells).astype(int)
    guides = guides.assign(line=line, pathway=pathway)
    sublib = (tg.groupby(["Guide", "orig.ident"]).size().rename("cells").reset_index()
              .assign(line=line, pathway=pathway))
    # units
    unit = ms.units(meta)
    g = guides.groupby("target")
    for name, (n_ref, n_build) in ms.BUDGETS.items():
        unit[f"model_available_{name}"] = unit.target.map(
            g.assessment_after_reserve.min().ge(n_ref + n_build) & g.size().eq(3)).astype(bool)
    unit["min_guide_rep1"] = unit.target.map(g.cells_rep1.min())
    unit["min_guide_rep2"] = unit.target.map(g.cells_rep2.min())
    score = tg.groupby("target").mixscale_score
    unit["authors_score_default_one"] = unit.target.map(score.agg(lambda s: bool(np.allclose(s, 1.0)))).astype(bool)
    unit["authors_score_constant"] = unit.target.map(score.agg(lambda s: s.nunique(dropna=True) <= 1)).astype(bool)
    unit["authors_score_missing"] = unit.target.map(score.agg(lambda s: int(s.isna().sum())))
    unit["gene_number"] = [gene_number(pathway, t, object_targets) for t in unit.target]
    unit["target_in_matrix"] = unit.target.isin(symbols)
    unit["target_detected_cal_nt"] = [float(detected[symbols.get_loc(t)] / len(cal)) if t in symbols else np.nan
                                      for t in unit.target]
    unit["target_measurable"] = [bool(usable[symbols.get_loc(t)]) if t in symbols else False for t in unit.target]
    unit["knockdown_informative"] = unit.target_detected_cal_nt.ge(MIN_DETECTION)
    unit["in_our_cohort"] = unit.target.isin(cohort)
    # Hallmark mapping (exact symbols); target-excluded programme sizes per unit
    names = sorted(hallmark)
    measurable_members = {p: set(symbols[symbols.isin(hallmark[p]) & usable]) for p in names}
    hm = pd.DataFrame([dict(line=line, pathway=pathway, programme=p, members=len(hallmark[p]),
                            in_matrix=int(symbols.isin(hallmark[p]).sum()), measurable=len(measurable_members[p]))
                       for p in names])
    retained = [p for p in names if len(measurable_members[p]) >= 10]
    lost = [";".join(p for p in retained if len(measurable_members[p] - {t}) < 10) for t in unit.target]
    unit["programmes_target_excluded"] = [len(retained) - (len(s.split(";")) if s else 0) for s in lost]
    unit["programmes_lost_by_exclusion"] = lost
    unit = unit.assign(line=line, pathway=pathway)
    # zero-SD check of the programme scores of calibration NT cells (no target exclusion)
    zero_sd, min_sd = None, None
    if X is not None:
        usable_h = ar.measurable(X, cal, 0.01)
        M, mnames = ar.membership_matrix(hallmark, hsym, usable_h)
        Y_cal = ar.log_normalise(X[cal], meta.total_counts.to_numpy()[cal])
        members = M.sum(axis=0)
        keep = members >= 10
        S = (Y_cal @ M[:, keep]) / members[keep]
        sd = np.asarray(S).std(axis=0, ddof=1)
        zero_sd, min_sd = int((~(np.isfinite(sd) & (sd > 0))).sum()), float(np.nanmin(sd))
        hm["calibration_sd"] = hm.programme.map(dict(zip(np.asarray(mnames)[keep], sd)))
        assert int(keep.sum()) == len(retained), "programme retention differs between the two measurability paths"
    row = dict(line=line, pathway=pathway, cells=len(meta), genes=len(genes), targets=int(tg.target.nunique()),
               targets_3_guides=int(unit.n_guides.eq(3).sum()), guides=int(tg.Guide.nunique()),
               nt_guides=int(meta.loc[nt, "Guide"].nunique()), nt_cells=int(nt.sum()),
               pool_calibration=sizes["calibration"], pool_construction=sizes["construction"],
               pool_evaluation=sizes["evaluation"], **gate,
               units_B120=int(unit.available_B120.sum()), units_B60=int(unit.available_B60.sum()),
               model_units_B120=int(unit.model_available_B120.sum()), model_units_B60=int(unit.model_available_B60.sum()),
               median_umi_all=float(meta.total_counts.median()), median_umi_nt=float(meta.total_counts[nt].median()),
               median_genes_nt=float(meta.n_genes_detected[nt].median()),
               measurable_genes=int(usable.sum()), programmes_retained=len(retained),
               programmes_zero_sd_cal_nt=zero_sd, programme_min_sd_cal_nt=min_sd,
               hallmark_members_in_matrix=int(symbols.isin(set.union(*hallmark.values())).sum()),
               hallmark_members_measurable=int((symbols.isin(set.union(*hallmark.values())) & usable).sum()),
               cells_rep1=int((~rep2).sum()), cells_rep2=int(rep2.sum()), nt_rep1=int((nt & ~rep2).sum()),
               nt_rep2=int((nt & rep2).sum()), nt_rep2_share=nt_rep2_share,
               median_umi_nt_rep1=float(meta.total_counts[nt & ~rep2].median()),
               median_umi_nt_rep2=float(meta.total_counts[nt & rep2].median()),
               sublibraries=int(meta["orig.ident"].nunique()),
               sublibraries_rep1=int(meta.loc[~rep2, "orig.ident"].nunique()),
               sublibraries_rep2=int(meta.loc[rep2, "orig.ident"].nunique()),
               sublibraries_shared=int(len(set(meta.loc[~rep2, "orig.ident"]) & set(meta.loc[rep2, "orig.ident"]))),
               cross_replicate_pairs=integ.get("cross_replicate_pairs"),
               cross_replicate_same_guide_share=integ.get("cross_replicate_same_guide_share"),
               total_differs_from_nCount=int((meta.total_counts.to_numpy() != meta.nCount_RNA.to_numpy()).sum()),
               outside_authors_filter=int(((meta.nFeature_RNA < 500) | (meta["percent.mito"] > 20)).sum()),
               knockdown_informative_targets=int(unit.knockdown_informative.sum()),
               integrity_passed=bool(integ["passed"]))
    out = dict(row=row, unit=unit, guides=guides, hm=hm, integ=dict(line=line, pathway=pathway, **integ),
               nt_pool=nt_pool, sublib=sublib, detected=detected, genes=genes, n_cal=len(cal),
               nt_guides=sorted(set(meta.loc[nt, "Guide"])))
    return out


def main():
    hallmark = {k: set(v) for k, v in read_gmt(ROOT / GMT).items()}
    cohort = sorted(load_yaml(ROOT / "config/cohort.yml")["genes"])
    convert, exports = conversion_runs()
    verify_manifest(ROOT / SPREAD / "manifest.json")
    verify_manifest(ROOT / SIBLING_AUDIT / "manifest.json")
    inputs = [*convert.values(), *exports, GMT, "config/cohort.yml", f"{SPREAD}/manifest.json",
              f"{SPREAD}/guide_mapping.csv", f"{SPREAD}/resolved_guides.csv", f"{SIBLING_AUDIT}/manifest.json",
              f"{SIBLING_AUDIT}/cells_per_guide.csv"]
    with RunRecord("ms_audit", inputs, SOURCES, dict(convert_runs=convert, spread_run=SPREAD, sibling_audit=SIBLING_AUDIT,
                                                       budgets=ms.BUDGETS, reserve=RESERVE), seconds=6600) as run:
        for p, digest in exports.items():                  # the exports read are the ones the conversions wrote
            if run.record["inputs_before"][p] != digest:
                raise ValueError(f"export differs from its conversion manifest: {p}")
        object_targets = {}
        for pathway in ms.PATHWAYS:          # the object's targets: the union over its six lines
            object_targets[pathway] = sorted(set().union(*(set(ms.read_cells(ROOT / ms.export_dir(l, pathway)).gene)
                                                          for l in ms.LINES)) - {"NT"})
        parts = []
        for pathway in ms.PATHWAYS:
            for line in ms.LINES:
                print(f"{line} {pathway}", flush=True)
                parts.append(stratum(line, pathway, hallmark, cohort, object_targets[pathway]))
        tables, summary = assemble(parts, object_targets, cohort, ms.PATHWAYS)
        summary = dict(convert_runs=convert, **summary)
        for name, table in tables.items():
            save_csv(run.dir / name, table)
        write_json(run.dir / "integrity.json", [p["integ"] for p in parts])
        write_json(run.dir / "audit_summary.json", summary)
        run.finish()


def assemble(parts, object_targets, cohort, pathways):
    """Cross-stratum tables and the summary from the per-stratum parts."""
    strata = pd.DataFrame([p["row"] for p in parts])
    units = pd.concat([p["unit"] for p in parts], ignore_index=True)
    guides = pd.concat([p["guides"] for p in parts], ignore_index=True)
    hm = pd.concat([p["hm"] for p in parts], ignore_index=True)
    integ = [p["integ"] for p in parts]
    nt_pool = pd.concat([p["nt_pool"] for p in parts], ignore_index=True)
    sublib = pd.concat([p["sublib"] for p in parts], ignore_index=True)
    for pathway in pathways:                  # the six lines of one object share its gene list; objects differ
        lists = [p["genes"] for p in parts if p["row"]["pathway"] == pathway]
        assert all(g.equals(lists[0]) for g in lists), f"{pathway}: the lines of one object differ in genes"
    detection = None
    for p in parts:                           # gene x stratum detection counts; empty where a gene is not in the object
        column = pd.DataFrame({"gene": p["genes"].to_numpy(), f"{p['row']['line']}_{p['row']['pathway']}": p["detected"]})
        detection = column if detection is None else detection.merge(column, on="gene", how="outer", validate="one_to_one")
    detection = detection.sort_values("gene").reset_index(drop=True)
    # spacer identity: labels of the cells against the depth task's workbook / Dolcetto map (joins validated)
    mapping = pd.read_csv(ROOT / SPREAD / "guide_mapping.csv")
    resolved = pd.read_csv(ROOT / SPREAD / "resolved_guides.csv")
    guides = guides.merge(mapping[["target", "guide", "spacer", "identity_state", "mapping_state"]]
                          .rename(columns={"target": "map_target", "guide": "Guide"}),
                          on="Guide", how="left", validate="many_to_one")
    guides = guides.merge(resolved[["guide", "offset", "common_tss", "chrom", "strand", "cut_position"]]
                          .rename(columns={"guide": "Guide", "offset": "tss_offset_annotation"}),
                          on="Guide", how="left", validate="many_to_one")
    mapping_checks = dict(
        every_label_has_a_spacer=bool(guides.spacer.notna().all()),
        labels_without_spacer=sorted(guides.loc[guides.spacer.isna(), "Guide"].unique()),
        map_target_equals_target=bool((guides.map_target == guides.target).all()),
        identity_verified=bool(guides.identity_state.eq("verified").all()),
        identity_states={str(k): int(v) for k, v in guides.drop_duplicates("Guide").identity_state.value_counts().items()},
        mapping_states={str(k): int(v) for k, v in guides.drop_duplicates("Guide").mapping_state.value_counts().items()},
        unresolved_annotation=sorted(guides.loc[guides.tss_offset_annotation.isna(), "Guide"].unique()),
        one_spacer_per_label=bool(guides.groupby("Guide").spacer.nunique().le(1).all()),
        one_label_per_spacer=bool(guides.groupby("spacer").Guide.nunique().le(1).all()),
        distinct_targeting_guides=int(guides.Guide.nunique()), distinct_spacers=int(guides.spacer.nunique()))
    # recurrence of a spacer and of a gene across strata
    st = strata.set_index(["line", "pathway"])
    for name in ms.BUDGETS:
        guides[f"stratum_admitted_{name}"] = [bool(st.loc[(l, p), f"admitted_{name}"])
                                              for l, p in zip(guides.line, guides.pathway)]
        units[f"stratum_admitted_{name}"] = [bool(st.loc[(l, p), f"admitted_{name}"])
                                             for l, p in zip(units.line, units.pathway)]
    units["stratum_integrity"] = [bool(st.loc[(l, p), "integrity_passed"]) for l, p in zip(units.line, units.pathway)]
    uk = units.set_index(["line", "pathway", "target"])
    for name in ms.BUDGETS:
        guides[f"unit_available_{name}"] = [bool(uk.loc[(l, p, t), f"available_{name}"])
                                            for l, p, t in zip(guides.line, guides.pathway, guides.target)]
    agg = dict(strata=("cells", "size"), pathways=("pathway", lambda p: ",".join(sorted(set(p)))),
               lines=("line", lambda p: ",".join(sorted(set(p)))))
    agg.update({f"strata_ge{n}": ("cells", lambda c, n=n: int((c >= n).sum())) for n in CELL_LEVELS})
    spacers = guides.groupby(["Guide", "target", "spacer"]).agg(**agg).reset_index()
    gated = guides.loc[guides.stratum_admitted_B120 & guides.unit_available_B120].groupby("Guide").size()
    spacers["gated_available_B120"] = spacers.Guide.map(gated).fillna(0).astype(int)
    min_guide = guides.groupby(["line", "pathway", "target"]).cells.min()
    units["min_guide"] = [int(min_guide[(l, p, t)]) for l, p, t in zip(units.line, units.pathway, units.target)]
    sibling = sorted(set(pd.read_csv(ROOT / SIBLING_AUDIT / "cells_per_guide.csv").target.astype(str)) - {"NT"})
    gene_rows = []
    for gene, g in units.groupby("target"):
        ok = g.stratum_integrity & g.n_guides.eq(3)
        r = dict(target=gene, pathways=",".join(sorted(g.pathway.unique())), n_pathways=int(g.pathway.nunique()),
                 strata=len(g), available_B120=int(g.available_B120.sum()),
                 available_B120_gated=int((g.available_B120 & g.stratum_admitted_B120).sum()),
                 available_B60=int(g.available_B60.sum()),
                 available_B60_gated=int((g.available_B60 & g.stratum_admitted_B60).sum()),
                 lines_B120_gated=",".join(sorted(g.loc[g.available_B120 & g.stratum_admitted_B120, "line"].unique())),
                 shared_with_mixscape=gene in sibling, in_our_cohort=gene in cohort)
        r.update({f"strata_all_guides_ge{n}": int((ok & g.min_guide.ge(n)).sum()) for n in CELL_LEVELS})
        gene_rows.append(r)
    gene_table = pd.DataFrame(gene_rows)
    # one line under two or more stimuli: (line, gene) pairs by the number of pathways reaching a cell level
    stim = []
    for (line, gene), g in units.loc[units.stratum_integrity & units.n_guides.eq(3)].groupby(["line", "target"]):
        r = dict(line=line, target=gene, pathways_in_line=",".join(sorted(g.pathway)))
        r.update({f"pathways_all_guides_ge{n}": int(g.min_guide.ge(n).sum()) for n in CELL_LEVELS})
        r["pathways_B120_gated"] = int((g.available_B120 & g.stratum_admitted_B120).sum())
        stim.append(r)
    stimulus = pd.DataFrame(stim)
    summary = dict(
        strata=len(strata),
        admitted_B120=[f"{l}_{p}" for l, p in strata.loc[strata.admitted_B120, ["line", "pathway"]].to_numpy()],
        admitted_B60=[f"{l}_{p}" for l, p in strata.loc[strata.admitted_B60, ["line", "pathway"]].to_numpy()],
        units_B120_gated=int((units.available_B120 & units.stratum_admitted_B120).sum()),
        units_B60_gated_B60=int((units.available_B60 & units.stratum_admitted_B60).sum()),
        model_units_B120_gated=int((units.model_available_B120 & units.stratum_admitted_B120).sum()),
        units_B120_all_strata=int(units.available_B120.sum()),
        object_targets={p: len(t) for p, t in object_targets.items()}, paper_targets=PAPER_TARGETS,
        object_targets_match_paper={p: len(object_targets[p]) == PAPER_TARGETS[p] for p in pathways},
        distinct_targets=int(units.target.nunique()),
        targets_in_several_pathways=int(gene_table.n_pathways.ge(2).sum()),
        genes_by_gated_B120_contexts={str(k): int(v) for k, v in
                                      gene_table.available_B120_gated.value_counts().sort_index().items()},
        genes_ge3_gated_B120=int(gene_table.available_B120_gated.ge(3).sum()),
        genes_ge6_gated_B120=int(gene_table.available_B120_gated.ge(6).sum()),
        shared_with_mixscape=sorted(gene_table.loc[gene_table.shared_with_mixscape, "target"]),
        shared_with_our_cohort=sorted(gene_table.loc[gene_table.in_our_cohort, "target"]),
        mapping=mapping_checks,
        nt_guide_sets_equal_within_pathway={p: len({tuple(x["nt_guides"]) for x in parts
                                                    if x["row"]["pathway"] == p}) == 1 for p in pathways},
        integrity_passed_all=bool(all(i["passed"] for i in integ)),
        integrity_failed=[f"{i['line']}_{i['pathway']}" for i in integ if not i["passed"]],
        line_gene_pairs_two_or_more_pathways={f"ge{n}": int(stimulus[f"pathways_all_guides_ge{n}"].ge(2).sum())
                                              for n in CELL_LEVELS},
        line_gene_pairs_two_or_more_pathways_B120_gated=int(stimulus.pathways_B120_gated.ge(2).sum()))
    tables = {"strata.csv": strata, "units.csv": units, "guides.csv": guides, "hallmark_mapping.csv": hm,
              "spacers.csv": spacers, "genes.csv": gene_table, "line_gene_stimuli.csv": stimulus,
              "nt_guide_pool_replicate.csv": nt_pool, "guide_sublibrary.csv.gz": sublib,
              "calibration_detection.csv.gz": detection}
    return tables, summary


if __name__ == "__main__":
    main()
