"""Export the per-guide reproducibility table for VCC2026 idea I048 ("guide-aware transfer"), TASK.md stage 5.3.

One row per cohort guide (16 targets x 4 guides). Every value is copied from a verified run; nothing is recomputed:
the report's part 1 (per-guide `same`, cells, knockdown, depth offset), part 3 (target-level `same` and E before and
after the depth adjustment, the dominant-guide ratio, the held-out-role transfer change and mismatch share, and the
verdicts of every matrix column). The hand-off is the CSV and its sha256; nothing is written into ~/projects/VCC2026.

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        micromamba run -n ogfg python scripts/35_export_guide_reproducibility.py
"""
from pathlib import Path

import pandas as pd

from ogfg.manifest import sha256_file
from ogfg.run_record import RunRecord

ROOT = Path(__file__).resolve().parents[1]
PART1 = "results/runs/20260930T172437Z_two_for_all_part1"
PART3 = "results/runs/20261017T184810Z_two_for_all_part3"
OUT = "results/exports/guide_reproducibility_v1.csv"
TABLES = {"signal_noise": f"{PART1}/signal_noise.csv", "guide_table": f"{PART1}/guide_table.csv",
          "representation": f"{PART3}/t2_representation_verdicts.csv", "depth": f"{PART3}/t4_depth_targets.csv",
          "roles": f"{PART3}/t5_depth_roles.csv", "captures": f"{PART3}/t7_capture_verdicts.csv",
          "dominant": "results/runs/20261017T180412Z_depth_adjusted_transfer_v1/dominant_guide.csv"}


def read(key, **options):
    path = ROOT / TABLES[key]
    expected = path.with_name(path.name + ".sha256").read_text().split()[0]
    assert sha256_file(path) == expected, f"checksum mismatch: {path}"
    return pd.read_csv(path, **options)


def verdict(value):
    text = str(value)
    return {"True": "yes", "False": "no", "1.0": "yes", "0.0": "no"}.get(text, text)


def build():
    noise = read("signal_noise").set_index(["target", "guide"])
    guides = read("guide_table").rename(columns={"gene": "target"}).set_index(["target", "guide"])
    representation = read("representation", header=[0, 1], index_col=0)
    depth = read("depth", header=[0, 1], index_col=0)
    roles = read("roles", header=[0, 1], index_col=[0, 1])
    captures = read("captures", header=[0, 1], index_col=0)
    dominant = read("dominant")
    dominant = dominant.loc[dominant.variant == "unadjusted"].set_index("target")

    rows = []
    for (target, guide), g in guides.sort_index().iterrows():
        role = roles.loc[(target, guide)]
        row = {"target": target, "guide": guide, "spacer": g.spacer, "cells_day14": int(g.cells),
               "knockdown_log2_day14": g.kd, "knockdown_se_day14": g.se_guide,
               "depth_offset_log2_umi_day14": g.log2_UMI_vs_control,
               "same_guide_day14": noise.loc[(target, guide), "same_observed"],
               "same_target_day14": depth.loc[target, ("same", "unadjusted")],
               "E_target_day14": depth.loc[target, ("E", "unadjusted")],
               "E_target_day14_depth_adjusted": depth.loc[target, ("E", "adjusted")],
               "transfer_dcos_k3_heldout": role[("delta_cosine_k3", "unadjusted")],
               "transfer_dcos_k3_heldout_depth_adjusted": role[("delta_cosine_k3", "adjusted")],
               "mismatch_share_k1_heldout": role[("mismatch_share_k1", "unadjusted")],
               "mismatch_share_k1_heldout_depth_adjusted": role[("mismatch_share_k1", "adjusted")],
               "dominant_ratio_target": depth.loc[target, ("dominant_ratio", "unadjusted")],
               "dominant_guide_target": dominant.loc[target, "dominant_guide"],
               "is_dominant_guide": guide == dominant.loc[target, "dominant_guide"],
               "dominant_ratio_target_depth_adjusted": depth.loc[target, ("dominant_ratio", "adjusted")]}
        for v, name in [("V1", "V1"), ("V2*", "V2star"), ("V3", "V3")]:
            for column in ["H", "A", "C", "D"]:
                row[f"{name}_{column}"] = verdict(representation.loc[target, (v, column)])
            row[f"{name}_B_draws_of_20"] = int(representation.loc[target, (v, "B (of 20 draws)")])
        row["V2star_depth_adjusted"] = verdict(depth.loc[target, ("V2_star", "adjusted")])
        row["V3_depth_adjusted"] = verdict(depth.loc[target, ("V3", "adjusted")])
        for column, label in [("K562 Day 7", "K562_Day7"), ("K562 Day 10", "K562_Day10"), ("A549 Day 7", "A549_Day7")]:
            for v, name in [("V1", "V1"), ("V2*", "V2star"), ("V3", "V3")]:
                row[f"{name}_{label}"] = verdict(captures.loc[target, (v, column)])
        rows.append(row)
    table = pd.DataFrame(rows)
    assert len(table) == 64 and table.groupby("target").size().eq(4).all()
    return table


def main():
    sources = ["scripts/35_export_guide_reproducibility.py", "src/ogfg/run_record.py", "src/ogfg/manifest.py"]
    inputs = list(TABLES.values()) + [f"{PART1}/manifest.json", f"{PART3}/manifest.json",
                                      "results/runs/20261017T180412Z_depth_adjusted_transfer_v1/manifest.json"]
    with RunRecord("guide_reproducibility_export_v1", inputs, sources, parameters={"output": OUT}, seconds=600) as run:
        table = build()
        (ROOT / OUT).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(ROOT / OUT, index=False, float_format="%.6g")
        run.finish(extra={"rows": len(table), "columns": list(table.columns)}, external_outputs=[OUT])
    print(f"wrote {OUT}: {len(table)} rows, {table.shape[1]} columns")


if __name__ == "__main__":
    main()
