"""TSS annotation from a GENCODE GTF (brief §3.4): gene-level TSS = start for + strand, end for - strand."""
from __future__ import annotations

import gzip
import re
from pathlib import Path

import pandas as pd

_ATTR = re.compile(r'(\S+) "([^"]*)"')


def gene_tss_table(gtf_gz: str | Path) -> pd.DataFrame:
    rows = []
    with gzip.open(gtf_gz, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if p[2] != "gene":
                continue
            attrs = dict(_ATTR.findall(p[8]))
            start, end = int(p[3]), int(p[4])
            tss = start if p[6] == "+" else end
            rows.append((attrs.get("gene_name"), attrs.get("gene_id"), attrs.get("gene_type"), p[0], p[6], start, end, tss))
    return pd.DataFrame(rows, columns=["gene_name", "gene_id", "gene_type", "chrom", "strand", "start", "end", "tss"])


def neighbours_within(tss: pd.DataFrame, targets: list[str], max_kb: float) -> pd.DataFrame:
    """All annotated genes whose TSS lies within max_kb of a target's TSS (same chromosome), excluding the target itself.
    If a target symbol has several gene records, all are used (reported in the output)."""
    out = []
    for t in targets:
        for _, tr in tss[tss.gene_name == t].iterrows():
            same = tss[(tss.chrom == tr.chrom) & (tss.gene_name != t)].copy()
            same["distance_bp"] = (same.tss - tr.tss).abs()
            hit = same[same.distance_bp <= max_kb * 1000]
            for _, h in hit.iterrows():
                out.append({"target": t, "target_gene_id": tr.gene_id, "target_tss": tr.tss, "chrom": tr.chrom,
                            "neighbour": h.gene_name, "neighbour_gene_id": h.gene_id, "neighbour_type": h.gene_type,
                            "neighbour_tss": h.tss, "distance_bp": int(h.distance_bp)})
    return pd.DataFrame(out, columns=["target", "target_gene_id", "target_tss", "chrom", "neighbour", "neighbour_gene_id",
                                      "neighbour_type", "neighbour_tss", "distance_bp"])
