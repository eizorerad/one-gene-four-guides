#!/usr/bin/env python3
"""Check every number in `reports/report.md` against the tables its runs saved.

The report quotes the two consolidated runs and, since 17 October 2026, part 3 and the two notebooks it reads
(notebooks 11 and 12). Each number in its prose must be a value from a table of those runs (rounded to the number of
decimals it is written with), a value in their `facts.csv`, or one of the constants listed below (protocol settings and
quantities the report states as design, not as a result). Identifiers of part 3 (representations A-H, Day N, A549,
V1-V3, R_t) are removed with part 3's filter before the check. The check verifies provenance,
not meaning; the sentences are read against the tables by a person.

    micromamba run -n ogfg python scripts/25_check_report_numbers.py [--runs RUN1 RUN2]
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "two_for_all/_build"))
import audit_prose  # noqa: E402  (the shared number-matching rules)

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "config/cohort.yml").exists())
REPORT = ROOT / "reports/report.md"
DEFAULT_RUNS = ["20260930T172437Z_two_for_all_part1", "20260930T172351Z_two_for_all_part2",
                "20261017T184810Z_two_for_all_part3", "20261017T175313Z_notebook11_alt_representations",
                "20261017T184613Z_notebook12_timecourse_replication",
                "20261017T203902Z_metric_diagnostics_v1", "20261017T205711Z_metric_diagnostics_v1"]

# Part 4 (25 October 2026, decision 201) quotes these runs as well. The list is deliberately only the runs
# Part 4 cites, not every run in the project: a longer list would weaken the audit, because the check
# verifies provenance, not meaning. Adding sources can never unmatch a number already matched, so this
# extension does not change the status of any number of parts 1-3.
PART4_RUNS = ["20261021T161329Z_notebook01_6b", "20261021T202617Z_notebook01_7",
              "20261021T204823Z_notebook01_8", "20261022T081206Z_notebook01_9",
              "20261022T174230Z_notebook01_10",
              "20261022T143420Z_nb01_10_m0_gates", "20261022T150129Z_nb01_10_m1_normalisation",
              "20261022T171527Z_nb01_10_m2_sisters", "20261022T172129Z_nb01_10_m4_sequence_match",
              "20261022T150323Z_nb01_10_m5_replogle", "20261022T171559Z_nb01_10_m6_context",
              "20261022T171557Z_nb01_10_m7_captures",
              "20261018T182504Z_notebook13_external_check", "20261018T203302Z_external_composition_v1",
              "20261018T212948Z_dolcetto_spread_v1", "20261018T224816Z_own_designation_depth_v1",
              "20261024T092042Z_ms_ms12", "20261024T033116Z_ms_ms07_n4",
              "20261024T084338Z_ms_ms10_designation", "20261024T052432Z_ms_recurrence",
              "20261025T140548Z_p4_c1_sites", "20261026T002108Z_p4_g2_summary",
              "20261025T183744Z_p4_c1_calibrate",
              # the dated notes of 29 October 2026 (C2's result, the K562 envelope calibration), same rule
              "20261029T062108Z_p4_c2_admission_collect", "20261029T070018Z_p4_c2_real",
              "20261029T122138Z_p4_c2_envelope_collect", "20261029T124011Z_p4_notebook16",
              "20261027T224810Z_p4_c2_envelope_reproduce", "20261028T044327Z_p4_c2_envelope_depth_reproduce"]
DEFAULT_RUNS = DEFAULT_RUNS + PART4_RUNS

# Identifiers Part 4 writes that are not quantities, removed before the check exactly as part 3's filter
# removes its own (representations A-H, Day N, V1-V3). Defined here rather than in two_for_all/_build, which
# this task does not modify.
PART4_NOT_NUMBERS = re.compile(
    r"(?:\b01\.(?:1|2|5|6b?|7|8|9|10)\b|\bms\d{2}\b|\bmx\d{2}\b|\bL\d(?:a|b)?\b|\bN\d(?:a|x)?(?:-KD)?\b"
    r"|\bF\d[ab]?\b|\bM\d\b|\bG\d\b|\bS\d\b|\bT\d(?:a|d)?\b|\bD\d\b|\bB\d+\b|\bg\d\b"
    r"|\bR\s*>\s*4\b|\bH3K\d+me\d\b|\bH3K\d+ac\b|\bCP10k\b|\bHT29\b|\bBXPC3\b|\bMCF7\b"
    r"|\bHAP1\b|\bK562\b|\bTHP-?1\b|\bIFN-?.{0,2}\b|\bIFNB\b|\bIFNG\b|\bTNFA\b|\bTGFB1?\b|\bINS\b"
    r"|\bEPB41L2\b|\bSH3KBP1\b|\bZFC3H1\b|\bCOTL1\b|\bSTK24\b|\bIFT25\b|\bPDHA1\b|\bCTBP1\b"
    r"|\bRPL29\b|\bMGAT4B\b|\bNDUFV2\b|\bSPAG7\b|\bTMED4\b|\bTMSB10\b|\bETHE1\b|\bGNG5\b|\bMPG\b"
    r"|\bLRRC42\b|\bSQSTM1\b|\bTTLL12\b|\bWDFY3\b|\bC4orf48\b|\bIMPDH1\b|\bITGA5\b|\bPLAUR\b"
    r"|\bPPP3CA\b|\bVPS28\b|\bNCL\b|\bPAXT\b|\bSNHG\b|\bDANCR\b|\bDolcetto\b|\bhg38\b|\bv32\b"
    r"|\bGENCODE\b|\bNGG\b|\bNAG\b|\bUMI\b|\bSet\s*A\b)")

# Values the report states as design or as external settings, not as results of these runs.
EXTRA_CONSTANTS = {
    # Repository facts stated by section 10's dated note of 26 October 2026. These are properties of this
    # repository, not outputs of any run, so no manifest can carry them; without this declaration they would
    # pass the audit only by coinciding with an unrelated table value, which is precisely the failure mode
    # consultation 204 named when it observed that "0 unmatched" is provenance checking, not semantics.
    347,            # tests in the suite, `pytest -q`, 26 October 2026
    22,             # runs quoted by Part 4, i.e. len(PART4_RUNS) above
    -4.32,          # Jost et al. 2020 misassignment threshold, quoted as a protocol constant
    0.94,           # Drepanos et al. 2026 guide-concordance AUC, quoted from the source paper
    0.4, 40.0,      # the 40% fitting share of the split (decision 007)
    0.6, 60.0,      # the 60% assessment share
    0.75, 3 / 4,    # the two-source averaging ratio, stated as design algebra
    2026.0, 2020.0, 2025.0,   # years in citations
    21282294.0,     # the Zenodo record id
    20722064.0,     # the Zenodo record id of the timecourse captures (part 3)
    250.0,          # synthetic datasets per model scenario (decision 006)
    0.015,          # the V2* precision threshold of alt-representation-v1, quoted in the stage-A appendix (decision 023)
}


BORROWED = ROOT / "reports/borrowed_numbers.csv"
# Run tables superseded by a later run of the same analysis: not admissible as sources.
SUPERSEDED = {"20261017T203902Z_metric_diagnostics_v1": {"budget_placebo_summary.csv"}}


def borrowed_values(source_table=BORROWED):
    """Numbers quoted from a designated source table, each verified against a pinned snapshot (decision 023).

    Every row names the snapshot of the source file kept in this repository, its sha256 (which must match), and a
    locator: `json:key.key[i]` (the value admitted is the one stored there, which must round to the number as written,
    times 100 for a percentage) or a verbatim passage of the source that contains the number as written (the value
    admitted is the number as written, divided by 100 for a percentage). A failed row stops the check."""
    assert source_table.exists(), f"missing report sources: {source_table}"
    table = pd.read_csv(source_table, dtype=str, keep_default_na=False)
    values = []
    for row in table.itertuples(index=False):
        snapshot = ROOT / row.snapshot
        digest = hashlib.sha256(snapshot.read_bytes()).hexdigest()
        assert digest == row.sha256, f"borrowed number {row.written!r}: snapshot {row.snapshot} changed"
        scale = 100 if row.percent == "yes" else 1
        written = float(row.written)
        if row.locator.startswith("json:"):
            node = json.loads(snapshot.read_text(encoding="utf-8"))
            for part in re.findall(r"[^.\[\]]+|\[\d+\]", row.locator[5:]):
                node = node[int(part[1:-1])] if part.startswith("[") else node[part]
            decimals = len(row.written.split(".")[1]) if "." in row.written else 0
            assert abs(round(float(node) * scale, decimals) - written) < 1e-9, f"borrowed {row.written!r} != {node}"
            values.append(float(node))
        else:
            assert row.locator in snapshot.read_text(encoding="utf-8"), f"borrowed {row.written!r}: passage not in {row.snapshot}"
            assert row.written in row.locator, f"borrowed {row.written!r} is not in its passage"
            values.append(written / scale)
    return values


def facts_values(run_dir):
    path = run_dir / "facts.csv"
    if not path.exists():
        return []
    return [float(v) for v in pd.to_numeric(pd.read_csv(path)["value"], errors="coerce").dropna()]


def manifest_values(run_dir):
    """Provenance the report quotes from the run itself: the prose audit of the notebook and the English file count."""
    manifest = json.loads((run_dir / "manifest.json").read_text())
    values = [float(manifest["english_check_files"])] if "english_check_files" in manifest else []
    if "prose_audit" in manifest:
        values += [float(manifest["prose_audit"]["blocks"]), float(manifest["prose_audit"]["numbers_checked"])]
    return values


def json_summary_values(run_dir):
    """Numeric leaves of a run's own JSON summaries (`summary.json`, `*_summary.json`, `parameters.json`).

    These are run outputs like any other: each has a `.sha256` sibling and is listed in the manifest. Several
    Part-4 quantities (permutation maxima, depletion statistics, screen counts) are recorded only there.
    """
    values = []

    def walk(node):
        if isinstance(node, bool):
            return
        if isinstance(node, (int, float)):
            values.append(float(node))
        elif isinstance(node, dict):
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    for path in sorted(run_dir.glob("*.json")):
        if path.name in ("manifest.json", "computation_manifest.json"):
            continue
        try:
            walk(json.loads(path.read_text()))
        except (ValueError, OSError):
            continue
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="*", default=DEFAULT_RUNS)
    parser.add_argument("--report", default=None, help="check another markdown file (default: reports/report.md)")
    args = parser.parse_args()
    report_path = Path(args.report).resolve() if args.report else REPORT

    facts = []
    for name in args.runs:
        run_dir = ROOT / "results/runs" / name
        assert run_dir.is_dir(), f"missing run: {run_dir}"
        skip = SUPERSEDED.get(name, set())
        facts += audit_prose.table_facts(run_dir, [p.stem for p in sorted(run_dir.glob("*.csv")) if p.name not in skip])
        facts += facts_values(run_dir)
        facts += manifest_values(run_dir)
        if name in PART4_RUNS:
            facts += json_summary_values(run_dir)
    facts += list(EXTRA_CONSTANTS)
    borrowed = borrowed_values()
    facts += borrowed
    update_values = borrowed_values(ROOT / "reports/evidence_2026-11-18/numeric_sources.csv")
    facts += update_values

    text = report_path.read_text(encoding="utf-8")
    text = re.sub(r"\]\([^)]*\)", "]", text)                                       # link targets
    text = re.sub(r"\b\d{1,2}\s+(?:October|октября)\b", " ", text)                  # dates in words
    text = audit_prose.EXTRA_NOT_NUMBERS["part3"].sub(" ", text)
    text = PART4_NOT_NUMBERS.sub(" ", text)
    # the tables of section 6 are printed from the same saved tables; check them with the prose
    checked, unmatched = audit_prose.check_block(text, facts)
    report = {"report": str(report_path.relative_to(ROOT)), "runs": args.runs, "borrowed_numbers": len(borrowed),
              "november_source_values": len(update_values), "numbers_checked": checked, "unmatched": unmatched}
    print(json.dumps(report, indent=1, ensure_ascii=False))
    return 1 if unmatched else 0


if __name__ == "__main__":
    sys.exit(main())
