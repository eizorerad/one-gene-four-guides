"""Check file integrity and reconcile study exports with the published tables."""

import sys
from hashlib import sha256

import numpy as np
import pandas as pd
import results as r

sys.path.insert(0, str(r.ROOT / "analysis/src"))
from ogfg.guide_context import cochran_q
from ogfg.guide_response import bh_log10

CHECKS = r.ROOT / "checks"
PAPER = r.ROOT / "source/data"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_inputs():
    inventory = pd.read_csv(r.INPUT / "inputs.tsv", sep="\t")
    for row in inventory.itertuples():
        source = r.INPUT / row.name
        check(
            sha256(source.read_bytes()).hexdigest() == row.sha256,
            f"Changed input: {source}",
        )
    for line in (r.ROOT / "data/SHA256SUMS").read_text().splitlines():
        expected, file = line.split("  ", 1)
        check(
            sha256((r.ROOT / file).read_bytes()).hexdigest() == expected,
            f"Changed export: {file}",
        )
    print(f"Input checksums agree, including {len(inventory)} notebook inputs.")


def verify_statistics():
    """Apply the original statistical functions to the saved guide-level inputs."""
    guides = pd.read_csv(r.INPUT / "guide_table.csv")
    strength = pd.read_csv(r.INPUT / "heterogeneity.csv", index_col="gene")
    check(
        guides.groupby("gene").size().eq(4).all() and len(guides) == 64, "Panel changed"
    )
    for gene, group in guides.groupby("gene"):
        q, p = cochran_q(group.kd.to_numpy(), group.se_guide.to_numpy())
        np.testing.assert_allclose(
            [q, p], strength.loc[gene, ["Q", "p"]].astype(float), rtol=1e-10
        )
    check((strength.p < 0.05 / 16).sum() == 9, "Knockdown count changed")
    panels = pd.read_csv(r.INPUT / "volcano_COTL1.csv.gz")
    check(
        panels.groupby("panel").size().tolist() == [8448] * 5, "Volcano panels changed"
    )
    for _, group in panels.groupby("panel"):
        corrected = bh_log10(group.log10p.to_numpy())
        np.testing.assert_allclose(corrected, group.log10q, atol=1e-10, rtol=1e-10)
    print("Statistics · 16 Cochran tests and 42,240 volcano q-values agree.")


def verify_cotl1():
    guides, ci = r.guide_strength()
    saved = pd.read_csv(CHECKS / "cotl1_contrast.csv").iloc[0]
    np.testing.assert_allclose(ci, saved.loc[ci.index].astype(float), atol=1e-12)
    check(
        ci.low95 < 0 < ci.high95 and guides.cells.sum() == 5265,
        "All-cell contrast changed",
    )
    np.testing.assert_allclose(
        ci[["estimate_log2", "low95", "high95"]], [-0.47, -1.09, 0.15], atol=0.005
    )
    counts, overlap, hits = r.volcano()
    np.testing.assert_array_equal(
        counts[["down", "up", "N"]], [[23, 30, 795], [0, 2, 795]]
    )
    np.testing.assert_allclose(counts.iloc[:, -1], [-3.19, -3.54], atol=0.005)
    np.testing.assert_array_equal(overlap, [[18, 8428], [5, 19]])
    check(
        set(hits.gene) == set(pd.read_csv(CHECKS / "shared_sites.csv").gene),
        "Candidate genes changed",
    )
    check(
        len(hits.drop_duplicates(["chrom", "site_start", "strand"])) == 4,
        "Site count changed",
    )
    print(
        f"COTL1 · g4 minus g2 {ci.estimate_log2:.2f} [{ci.low95:.2f}, {ci.high95:+.2f}], 53 vs 2 changes, five genes at four sites."
    )


def verify_captures():
    observed = r.controls()
    saved = pd.read_csv(
        CHECKS / "capture_controls.csv", index_col="gene", na_values=["—"]
    )
    pd.testing.assert_frame_equal(
        observed.loc[saved.index, saved.columns].round(3), saved, check_names=False
    )
    check(
        (observed[[r.CONTROL, r.MIXED]] > 0.75).sum().tolist() == [12, 0],
        "Mixed control comparison changed",
    )
    check((observed[r.CONTROL] > 0.80).sum() == 9, "Cutoff sensitivity changed")
    check(
        observed[[r.CONTROL, r.MIXED]].count().eq(16).all(),
        "Incomplete day-14 comparison",
    )
    print("Day 14 · 12/16 above 0.75 with CRISPRi controls, 0/16 with mixed controls.")


def verify_transfer():
    delta, summary = r.transfer()
    saved = pd.read_csv(
        CHECKS / "paired_changes.csv", index_col=["target", "split"]
    ).sort_index()
    check(
        delta.shape == (320, 2) and not delta.isna().any().any(),
        "Incomplete paired splits",
    )
    pd.testing.assert_frame_equal(delta, saved, atol=1e-12, rtol=1e-12)
    output = pd.read_csv(PAPER / "pool.csv", index_col="target").sort_index()
    pd.testing.assert_frame_equal(
        summary[output.columns], output, atol=1e-12, rtol=1e-12
    )
    check(
        set(summary.index[summary.cosine_better_splits_k3 == 20]) == {"CTBP1", "PDHA1"},
        "Consistent winners changed",
    )
    for metric, median_wins, consistent_wins in [("cosine", 7, 2), ("mse", 14, 6)]:
        check(
            (summary[f"delta_{metric}_k3"] < 0).sum() == median_wins
            and (summary[f"{metric}_better_splits_k3"] == 20).sum() == consistent_wins,
            f"Pooling counts changed for {metric}",
        )
    components = pd.read_csv(r.TRANSFER / "decomposition.csv")
    mismatch = (
        components.groupby(["target", "split", "k"]).mean_mismatch.mean().unstack()
    )
    ref = pd.read_csv(
        CHECKS / "mean_mismatch.csv", index_col=["target", "split"]
    ).sort_index()
    check(mismatch.index.equals(ref.index), "Mismatch indices differ")
    np.testing.assert_allclose(mismatch, ref[["1", "2", "3"]], atol=1e-12)
    print(
        "Transfer · 320 paired differences agree. Median error fell for 7 targets "
        "by cosine distance and 14 by MSE, with 2 and 6 improving in all 20 splits."
    )


def verify_external():
    recurrence, p, strata, flagged = r.external()
    check(
        recurrence.index.is_unique and recurrence.count() == 151,
        "External cohort changed",
    )
    check(
        round(recurrence.mean(), 4) == 0.0193 and p == 0.0052,
        "External estimate changed",
    )
    check(
        strata.idxmax() == "MCF7_TNFA" and strata.max() == 0.115, "Sensitivity changed"
    )
    np.testing.assert_array_equal(flagged, [[0, 11], [5, 14]])
    tests = pd.read_csv(CHECKS / "recurrence_tests.csv", index_col="test")
    check(
        tests.at["N1", "genes"] == 151 and round(tests.at["N1", "p_holm"], 4) == 0.0004,
        "Primary recurrence test changed",
    )
    print(
        "Jiang · 151 genes, mean 0.0193, residual p = 0.0052, maximum omission p = 0.115."
    )


if __name__ == "__main__":
    verify_inputs()
    verify_statistics()
    verify_cotl1()
    verify_captures()
    verify_transfer()
    verify_external()
