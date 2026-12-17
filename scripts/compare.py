"""Compare fresh numbers with the publication snapshot. Never supply inputs to the analysis."""

from pathlib import Path
import argparse
import json
import os
import pandas as pd
import numpy as np

BASE = Path(__file__).resolve().parents[1]
FRESH = Path(os.environ.get("OGFG_WORK", BASE / "analysis/work")).resolve() / "rebuilt"
DATA = Path("notebooks/data")
RUNS = Path("data/runs")


def compare(path, keys, columns=None, select=None, atol=1e-9):
    tables = []
    for root in (BASE, FRESH):
        df = pd.read_csv(root / path)
        if select is not None:
            df = df.query(select)
        df = df.set_index(keys.split(), verify_integrity=True).sort_index()
        tables.append(df)
    original, new = tables
    use = columns.split() if columns else list(original)
    pd.testing.assert_frame_equal(
        original[use], new[use], check_dtype=False, atol=atol, rtol=1e-7
    )
    print(f"{path}: {len(new):,} matching rows ({len(use)} columns)")


def panel():
    for filename, keys, cols in [
        ("guide_table", "gene guide", None),
        ("heterogeneity", "gene", "Q p spread min_kd max_kd heterogeneous"),
        ("association_A", "feature", None),
        (
            "panel_N120",
            "target",
            "same other E E_above_null E_depth_adjusted same_depth_adjusted",
        ),
        ("moved_genes_panel_summary", "gene panel", "N down up hits"),
        ("cotl1_map", "programme", None),
        ("pdha1_rpl29_maps", "target programme", None),
        ("ctcf_guides", "gene guide", None),
        ("ctcf_endpoints", "set", None),
        ("cotl1_locator_cpg", "site", None),
        ("cotl1_locator_lanes", "offset", None),
    ]:
        compare(DATA / f"{filename}.csv", keys, cols)
    compare(DATA / "volcano_COTL1.csv.gz", "gene panel")
    compare(Path("source/data/ctcf_tests.csv"), "endpoint")
    compare(Path("source/data/heme_weighted.csv"), "group")
    compare(Path("checks/shared_sites.csv"), "gene", "mismatches")

    # The integer labels are arbitrary. Compare the partition into shared sites.
    def groups(root):
        rows = pd.read_csv(root / "checks/shared_sites.csv")
        return sorted(
            tuple(sorted(block.gene)) for _, block in rows.groupby("site_group")
        )

    if groups(BASE) != groups(FRESH):
        raise ValueError("Shared genomic sites changed")
    compare(
        RUNS / "20260927T202534Z_notebook01_5/promoter_sites_le3mm.csv",
        "Guide gene",
        "chrom site_start strand mismatches private_z",
        atol=1e-6,
    )
    for name, folder in json.loads(
        (BASE / "analysis/config/timecourse_runs_v1.json").read_text()
    )["runs"].items():
        if name != "audit":
            compare(RUNS / Path(folder).name / "part1.csv", "target")
    for name in ["combination_summary", "decomposition"]:
        compare(
            RUNS / "20260909T151137Z_guide_transfer_v1" / (name + ".csv"),
            "target split heldout k sources",
        )
    for name in ["paired_changes", "mean_mismatch"]:
        compare(Path("checks") / (name + ".csv"), "target split")


def external():
    # Some low-expression targets have no finite bootstrap estimate. These units
    # remain in the programme comparison but cannot enter the knockdown test.
    path = (
        FRESH.parent / "results/runs/20261023T165524Z_ms_classw_prepare/units_index.csv"
    )
    units = pd.read_csv(path)
    by_target = units.drop_duplicates(
        ["line", "pathway", "target"]
    ).target.value_counts()
    observed = (
        len(units),
        units.groupby(["line", "pathway"]).ngroups,
        int((by_target >= 2).sum()),
    )
    if observed != (2484, 30, 151):
        raise ValueError(f"Unexpected external cohort {observed}")
    if not np.isfinite(
        units.loc[units.kd_informative, ["kd", "kd_se_guide"]].to_numpy()
    ).all():
        raise ValueError("Non-finite knockdown in the informative subset")
    print("All informative knockdown estimates and standard errors are finite.")
    compare(
        RUNS / "20261024T052432Z_ms_recurrence/genes.csv",
        "variant target",
        select="variant in ['primary','depth']",
    )
    path = RUNS / "20261029T070018Z_p4_c2_real"
    compare(path / "leave_out.csv", "left_out unit")
    expected, actual = [
        json.loads((r / path / "result.json").read_text()) for r in (BASE, FRESH)
    ]
    for label in ("decision", "primary", "equal_weight"):
        for name, value in expected[label].items():
            np.testing.assert_allclose(
                actual[label][name], value, atol=1e-10, rtol=1e-8
            )
    np.testing.assert_array_equal(
        expected["selection_ranks"], actual["selection_ranks"]
    )
    print("Residual test, equal-weight sensitivity and selection stability match.")


def calibration():
    compare(
        RUNS / "20261029T062108Z_p4_c2_admission_collect/rows.csv",
        "row",
        "panels rejections rate s2_lower s2_pass raw_crossings cap_share",
        select="kind=='size' and representation=='depth'",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "parts", nargs="*", help="panel, external or calibration. Default: all."
    )
    args = parser.parse_args()
    for section in args.parts or ["panel", "external", "calibration"]:
        {"panel": panel, "external": external, "calibration": calibration}[section]()
