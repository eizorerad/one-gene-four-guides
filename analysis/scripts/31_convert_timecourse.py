"""Convert one capture of Zenodo 20722064 with `scripts/01_convert_rds.R` (protocol timecourse-replication-v1).

Runs inside a dispatched job (`scripts/slurm/convert_timecourse.sbatch`), one file at a time. Verifies the raw file's
sha256 against `data/raw/CHECKSUMS.txt`, refuses an existing export, records the converter's log and its peak child
RSS, checks the export (shape, integer counts, totals, unique cells, the authors' coverage table) and writes `.sha256`
siblings. A failed or killed conversion leaves a failed manifest and its partial directory renamed `*.failed-<run>`;
a half-converted object is never used.

    python scripts/31_convert_timecourse.py K562_Day7
"""
import resource
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ogfg.manifest import sha256_file
from ogfg.run_record import RunRecord, write_json

CAPTURES = ("K562_Day4", "K562_Day7", "K562_Day10", "A549_Day7")
RAW = "data/raw/zenodo_20722064"


def main(capture):
    assert capture in CAPTURES, capture
    rds = f"{RAW}/{capture}.Rds"
    coverage = f"{RAW}/coverage/{capture}.csv"
    gmt = "data/raw/msigdb/h.all.v2025.1.Hs.symbols.gmt"
    listed = dict(line.split("  ", 1)[::-1] for line in (ROOT / "data/raw/CHECKSUMS.txt").read_text().splitlines())
    sources = ["scripts/31_convert_timecourse.py", "scripts/01_convert_rds.R", "docs/protocol/timecourse-replication-v1.md",
               "src/ogfg/run_record.py", "src/ogfg/manifest.py"]
    out = ROOT / "data/interim" / capture
    if out.exists():
        raise RuntimeError(f"Export destination already exists; verify its provenance before reuse: {out}")
    with RunRecord(f"timecourse_convert_{capture}", [rds, coverage, gmt], sources, dict(capture=capture), seconds=6600) as run:
        assert sha256_file(ROOT / rds) == listed[f"./{rds[len('data/raw/'):]}"], "raw file differs from CHECKSUMS.txt"
        rscript = Path(sys.executable).parent / "Rscript"
        command = [str(rscript), str(ROOT / "scripts/01_convert_rds.R"), str(ROOT / rds), str(out), str(ROOT / gmt)]
        try:
            with (run.dir / "conversion.log").open("w") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=6000)
        except BaseException:
            if out.exists():
                out.rename(out.with_name(f"{out.name}.failed-{run.dir.name}"))
            raise
        peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        cells = pd.read_csv(out / "cells.csv")
        genes = pd.read_csv(out / "genes_all.csv")
        p = np.fromfile(out / "counts_csc_p.float64.bin", dtype=np.float64)
        x = np.memmap(out / "counts_csc_x.int32.bin", dtype=np.int32, mode="r")
        assert len(p) == len(cells) + 1 and p[-1] == len(x) and (np.diff(p) >= 0).all()
        assert cells.cell.is_unique and genes.gene.notna().all()
        # L = the all-gene total of the deposited matrix; nCount_RNA is the object's own field, compared as a diagnostic
        differs = cells.total_counts.to_numpy() != cells.nCount_RNA.to_numpy()
        assert (np.asarray(x[: min(len(x), 50_000_000)]) > 0).all()
        published = pd.read_csv(ROOT / coverage).set_index("Guide")["n"].sort_index()
        observed = cells.groupby("Guide").size().sort_index()
        pd.testing.assert_series_equal(observed, published, check_names=False)
        exported = sorted(q for q in out.iterdir() if q.is_file())
        for q in exported:
            q.with_name(q.name + ".sha256").write_text(f"{sha256_file(q)}  {q.name}\n")
        write_json(run.dir / "export_check.json", dict(cells=len(cells), genes=len(genes), nnz=int(p[-1]),
                                                       guides=int(observed.size), coverage_equal=True,
                                                       cells_total_counts_differ_from_nCount_RNA=int(differs.sum()),
                                                       largest_total_counts_difference=float(np.abs(cells.total_counts - cells.nCount_RNA).max()),
                                                       median_total_counts=float(cells.total_counts.median()),
                                                       peak_child_rss_kib=int(peak)))
        (run.dir / "object_summary.txt").write_text((out / "object_summary.txt").read_text())
        run.finish(dict(conversion_argv=command, peak_child_rss_kib=int(peak),
                        r_version=subprocess.check_output([str(rscript), "--version"], text=True).strip()),
                   [str(q.relative_to(ROOT)) for q in exported])


if __name__ == "__main__":
    main(sys.argv[1])
