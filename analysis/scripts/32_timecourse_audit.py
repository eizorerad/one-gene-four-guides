"""Cohort audit of the converted captures (protocol timecourse-replication-v1), before any response vector.

For every converted capture (and Day 14 for comparison): guide identity by spacer (fails loudly), per-guide coverage of
the 64 cohort guides against the authors' tables, the control guides and their cells, the guide-derived `modality`
labels of the cohort guides, COTL1 g4's label, technical replicates (barcode suffix) and their depth, and which
cohort targets meet the coverage requirements (180 cells for part 1, 200 for the model and the transfer).

    python scripts/32_timecourse_audit.py K562_Day7 K562_Day10 A549_Day7 K562_Day4
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ogfg import timecourse as tc
from ogfg.io import load_yaml
from ogfg.manifest import sha256_file
from ogfg.run_record import RunRecord, write_json

PART1_CELLS, MODEL_CELLS = 180, 200
BOTH_LIBRARIES = {"COTL1_TACAACCTGGTGCGCGACGA"}       # the authors' `either` spacer within the cohort (COTL1 g4)
DAY14 = "K562_Day14_CRISPRi"


# The converter's Hallmark MTX cross-check copy is never read by stage 4. It was removed from every export after
# conversion to save Lustre quota (2026-10-17 15:55-16:01 UTC, each removal logged in logs/part3/quota_gate.log), so it
# is the one listed output that may be absent; if it exists it must still match. Every other output must match.
REMOVED_AFTER_CONVERSION = "counts_hallmark.mtx"


def verify_conversion(path):
    """verify_manifest for a conversion run, allowing only the removed MTX cross-check to be absent."""
    record = json.loads(path.read_text())
    if record["status"] != "completed":
        raise ValueError(f"Incomplete conversion run: {path}")
    if sha256_file(path) != path.with_name(path.name + ".sha256").read_text().split()[0]:
        raise ValueError(f"Manifest hash mismatch: {path}")
    for relative, digest in record["outputs"].items():
        if Path(relative).name == REMOVED_AFTER_CONVERSION and not (ROOT / relative).exists():
            continue
        if sha256_file(ROOT / relative) != digest:
            raise ValueError(f"Conversion output changed: {relative}")
    return record


def convert_run(capture):
    """The completed conversion run of a capture (exactly one)."""
    runs = sorted((ROOT / "results/runs").glob(f"*_timecourse_convert_{capture}"))
    done = [r for r in runs if json.loads((r / "manifest.json").read_text())["status"] == "completed"]
    if len(done) != 1:
        raise RuntimeError(f"{capture}: {len(done)} completed conversion runs")
    verify_conversion(done[0] / "manifest.json")
    return done[0]


def audit_capture(capture, cohort, coverage_path):
    source = ROOT / "data/interim" / capture
    meta = pd.read_csv(source / "cells.csv")
    matched = tc.match_cohort(meta.Guide, cohort)
    published = pd.read_csv(ROOT / coverage_path).set_index("Guide")["n"]
    observed = meta.groupby("Guide").size()
    pd.testing.assert_series_equal(observed.sort_index(), published.sort_index(), check_names=False)
    rows = []
    for m in matched.itertuples():
        cells = meta.loc[meta.Guide == m.label]
        labels = cells.modality.value_counts().to_dict() if "modality" in cells else {}
        rows.append(dict(capture=capture, target=m.target, guide=m.guide, label=m.label, cells=len(cells),
                         modality_labels=json.dumps(labels, sort_keys=True), both_libraries=m.label in BOTH_LIBRARIES))
    coverage = pd.DataFrame(rows)
    controls = meta.loc[meta.is_control]
    suffix = meta.cell.astype(str).str.extract(r"_(\d)$")[0].fillna("none")
    replicate = (meta.assign(replicate=suffix).groupby("replicate")
                 .agg(cells=("cell", "size"), median_total_counts=("total_counts", "median"),
                      median_genes=("n_genes_detected", "median")).reset_index().assign(capture=capture))
    usable = coverage.loc[~coverage.both_libraries] if capture != DAY14 else coverage
    excluded = sorted(set(coverage.target) - set(usable.target)) if capture != DAY14 else []
    usable = usable.loc[~usable.target.isin(excluded)]
    per_target = usable.groupby("target").cells.min()
    summary = dict(capture=capture, cells=len(meta), guides=int(observed.size),
                   control_guides=int(controls.Guide.nunique()), control_cells=len(controls),
                   control_modality_labels={str(k): int(v) for k, v in controls.modality.value_counts().items()} if "modality" in controls else {},
                   cohort_guides_matched=len(matched), other_labels_of_cohort_targets=len(matched.attrs["other_labels_of_cohort_targets"]),
                   excluded_targets=excluded, analysed_targets=len(per_target),
                   targets_part1=int((per_target >= PART1_CELLS).sum()), targets_model=int((per_target >= MODEL_CELLS).sum()),
                   smallest_cohort_guide=int(usable.cells.min()), median_total_counts=float(meta.total_counts.median()),
                   median_genes=float(meta.n_genes_detected.median()))
    assert summary["control_guides"] == 10, summary
    return coverage, replicate, summary


def main(captures):
    cohort = tc.cohort_table(load_yaml(ROOT / "config/cohort.yml")["genes"])
    convert_runs = {c: convert_run(c) for c in captures}
    inputs = ["config/cohort.yml", "data/raw/coverage/K562_Day14_CRISPRi.csv", f"data/interim/{DAY14}/cells.csv"]
    for capture, run in convert_runs.items():
        inputs += [str((run / "manifest.json").relative_to(ROOT)), f"data/interim/{capture}/cells.csv",
                   f"data/raw/zenodo_20722064/coverage/{capture}.csv"]
    sources = ["scripts/32_timecourse_audit.py", "src/ogfg/timecourse.py", "src/ogfg/run_record.py",
               "docs/protocol/timecourse-replication-v1.md", "docs/decisions/020-timecourse-replication.md"]
    with RunRecord("timecourse_audit_v1", inputs, sources, dict(captures=list(captures))) as run:
        frames, replicates, summaries = [], [], []
        for capture in [DAY14, *captures]:
            path = "data/raw/coverage/K562_Day14_CRISPRi.csv" if capture == DAY14 else f"data/raw/zenodo_20722064/coverage/{capture}.csv"
            coverage, replicate, summary = audit_capture(capture, cohort, path)
            frames.append(coverage)
            replicates.append(replicate)
            summaries.append(summary)
            print(json.dumps(summary, default=str), flush=True)
        coverage = pd.concat(frames, ignore_index=True)
        wide = coverage.pivot_table(index=["target", "guide"], columns="capture", values="cells").reset_index()
        coverage.to_csv(run.dir / "cohort_coverage_long.csv", index=False)
        wide.to_csv(run.dir / "cohort_coverage.csv", index=False)
        pd.concat(replicates, ignore_index=True).to_csv(run.dir / "replicates.csv", index=False)
        pd.DataFrame(summaries).to_csv(run.dir / "capture_summary.csv", index=False)
        write_json(run.dir / "audit.json", dict(captures=summaries,
                                                rule="guide identity by spacer; counts equal the authors' coverage tables; "
                                                     "COTL1 excluded from combined captures (g4 spacer in both libraries)"))
        run.finish(dict(passed=True))


if __name__ == "__main__":
    main(sys.argv[1:])
