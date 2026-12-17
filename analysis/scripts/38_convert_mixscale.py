"""Export the K562 and HT29 cells of one Mixscale pathway object (protocol external-replication-v1, stage 1).

Runs inside a dispatched job (`scripts/slurm/convert_mixscale.sbatch`). Verifies the raw object's sha256 against
`data/raw/CHECKSUMS.txt`, refuses existing exports, runs `scripts/38_convert_mixscale.R`, checks every export (CSC shape,
integer counts, totals, unique cells, one guide and one target per cell, guide naming, the paper's QC thresholds) and
writes `.sha256` siblings and a metadata audit: cells per guide, the non-targeting (NT) guides, the three control-pool
sizes the frozen per-guide split will produce (they depend on counts only), depth and the Mixscale score's coverage.
No expression value is used beyond the per-cell totals. Both lines are exported for every pathway; the control-pool
gate of the protocol decides which strata are analysed, not this script.

    python scripts/38_convert_mixscale.py TNFA

Mixscale series (agent/mixscale/TASK.md §2, 2026-10-23): `--lines` exports other lines of the object, `--step` names the
run and `--governing` replaces the protocol in the run's sources. The defaults keep the behaviour above unchanged:

    python scripts/38_convert_mixscale.py TNFA --lines A549,BXPC3,HAP1,HT29,K562,MCF7 --step ms_convert \
        --governing agent/mixscale/TASK.md
"""
import argparse
import resource
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ogfg.manifest import sha256_file
from ogfg.run_record import RunRecord, save_csv, write_json

PATHWAYS = ("IFNB", "IFNG", "INS", "TGFB", "TNFA")
LINES = ("K562", "HT29")
RAW = "data/raw/mixscale_10520190"
MIN_GENES, MAX_MITO = 500, 20.0          # the authors' cell filter (supplementary methods)


def pool_sizes(n):
    """Sizes of calibration / construction / evaluation for one control guide of n cells (np.array_split into 3)."""
    return [len(part) for part in np.array_split(np.arange(n), 3)]


def check_export(out, line, pathway):
    cells = pd.read_csv(out / "cells.csv", low_memory=False)
    genes = pd.read_csv(out / "genes_all.csv")
    p = np.fromfile(out / "counts_csc_p.float64.bin", dtype=np.float64)
    i = np.memmap(out / "counts_csc_i.int32.bin", dtype=np.int32, mode="r")
    x = np.memmap(out / "counts_csc_x.int32.bin", dtype=np.int32, mode="r")
    assert len(p) == len(cells) + 1 and p[0] == 0 and p[-1] == len(x) == len(i) and (np.diff(p) >= 0).all()
    assert int(i.min()) >= 0 and int(i.max()) < len(genes) and int(x.min()) > 0
    assert cells.cell.is_unique and genes.gene.notna().all() and genes.gene.is_unique
    assert (cells.total_counts > 0).all(), "every cell has a positive all-gene total"
    assert set(cells.Batch_info) <= {"Rep1", "Rep2"}, "replicate labels"
    assert set(cells.cell_type) == {line}, "one cell line per export"
    assert cells.guide.notna().all() and cells.gene.notna().all()
    nt = cells.gene.eq("NT")
    pattern = cells.guide.str.fullmatch(r"(.+)g(\d+)")
    assert pattern.all(), "guide names are <gene>g<k>"
    stem = cells.guide.str.replace(r"g\d+$", "", regex=True)
    assert (stem == cells.gene).all(), "guide stem equals the target column"
    differs = int((cells.total_counts.to_numpy() != cells.nCount_RNA.to_numpy()).sum())
    guides = (cells.groupby(["gene", "guide"]).size().rename("cells").reset_index()
              .assign(line=line, pathway=pathway, is_nt=lambda d: d.gene.eq("NT")))
    ntg = guides.loc[guides.is_nt].sort_values("guide")
    sizes = np.array([pool_sizes(n) for n in ntg.cells]).sum(axis=0) if len(ntg) else np.zeros(3, int)
    targets = guides.loc[~guides.is_nt].groupby("gene").agg(n_guides=("guide", "nunique"), smallest=("cells", "min"),
                                                              cells=("cells", "sum"))
    score = cells.loc[~nt].groupby("gene").mixscale_score.agg(lambda s: bool(np.allclose(s, 1.0)))
    audit = dict(line=line, pathway=pathway, cells=len(cells), genes=len(genes), nnz=int(p[-1]),
                 nt_cells=int(nt.sum()), nt_guides=int(len(ntg)), pool_calibration=int(sizes[0]),
                 pool_construction=int(sizes[1]), pool_evaluation=int(sizes[2]), smallest_pool=int(sizes.min()),
                 targets=int(len(targets)), targets_3_guides=int(targets.n_guides.eq(3).sum()),
                 targets_3_guides_ge180=int((targets.n_guides.eq(3) & targets.smallest.ge(180)).sum()),
                 median_umi_all=float(cells.total_counts.median()), median_umi_nt=float(cells.total_counts[nt].median()),
                 median_genes_nt=float(cells.n_genes_detected[nt].median()),
                 total_counts_differ_from_nCount_RNA=differs,
                 cells_below_500_genes=int((cells.nFeature_RNA < MIN_GENES).sum()),
                 cells_above_20pct_mito=int((cells["percent.mito"] > MAX_MITO).sum()) if "percent.mito" in cells else None,
                 replicate_counts={str(k): int(v) for k, v in cells.Batch_info.value_counts().items()} if "Batch_info" in cells else None,
                 replicate_by_sublibrary={str(k): {str(r): int(n) for r, n in v.items()} for k, v in
                                          cells.groupby("orig.ident").Batch_info.value_counts().unstack(fill_value=0)
                                          .to_dict(orient="index").items()} if "orig.ident" in cells else None,
                 cell_name_examples=cells.cell.head(3).tolist(),
                 targets_with_constant_mixscale_score=int(score.sum()),
                 mixscale_score_missing=int(cells.mixscale_score.isna().sum()))
    return audit, guides


def main(pathway, lines=LINES, step="external_convert", governing="docs/protocol/external-replication-v1.md"):
    assert pathway in PATHWAYS, pathway
    lines = tuple(lines)
    assert lines and len(set(lines)) == len(lines), lines
    rds = f"{RAW}/Seurat_object_{pathway}_Perturb_seq.rds"
    listed = dict(line.split("  ", 1)[::-1] for line in (ROOT / "data/raw/CHECKSUMS.txt").read_text().splitlines())
    sources = ["scripts/38_convert_mixscale.py", "scripts/38_convert_mixscale.R", governing,
               "src/ogfg/run_record.py", "src/ogfg/manifest.py"]
    outs = {line: ROOT / "data/interim" / f"mixscale_{line}_{pathway}" for line in lines}
    for out in outs.values():
        if out.exists():
            raise RuntimeError(f"Export destination already exists; verify its provenance before reuse: {out}")
    with RunRecord(f"{step}_{pathway}", [rds], sources, dict(pathway=pathway, lines=list(lines)), seconds=6600) as run:
        assert sha256_file(ROOT / rds) == listed[f"./{rds[len('data/raw/'):]}"], "raw file differs from CHECKSUMS.txt"
        rscript = Path(sys.executable).parent / "Rscript"
        command = [str(rscript), str(ROOT / "scripts/38_convert_mixscale.R"), str(ROOT / rds), str(ROOT / "data/interim"),
                   pathway, *lines]
        try:
            with (run.dir / "conversion.log").open("w") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=6000)
        except BaseException:
            for out in outs.values():
                if out.exists():
                    out.rename(out.with_name(f"{out.name}.failed-{run.dir.name}"))
            raise
        peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        audits, guide_tables, exported = [], [], []
        for line, out in outs.items():
            audit, guides = check_export(out, line, pathway)
            audits.append(audit); guide_tables.append(guides)
            for q in sorted(f for f in out.iterdir() if f.is_file() and not f.name.endswith(".sha256")):
                q.with_name(q.name + ".sha256").write_text(f"{sha256_file(q)}  {q.name}\n")
                exported.append(str(q.relative_to(ROOT)))
            (run.dir / f"object_summary_{line}.txt").write_text((out / "object_summary.txt").read_text())
        write_json(run.dir / "export_audit.json", audits)
        save_csv(run.dir / "guide_counts.csv", pd.concat(guide_tables, ignore_index=True))
        run.finish(dict(conversion_argv=command, peak_child_rss_kib=int(peak),
                        r_version=subprocess.check_output([str(rscript), "--version"], text=True).strip()), exported)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("pathway", choices=PATHWAYS)
    cli.add_argument("--lines", default=",".join(LINES), help="comma-separated cell lines (default: K562,HT29)")
    cli.add_argument("--step", default="external_convert", help="run name prefix; the pathway is appended")
    cli.add_argument("--governing", default="docs/protocol/external-replication-v1.md",
                     help="protocol or contract recorded among the run's sources")
    a = cli.parse_args()
    main(a.pathway, a.lines.split(","), a.step, a.governing)
