#!/usr/bin/env python3
"""Write `config/ctcf_sources_v1.json` from the ENCODE portal's own file records (CTCF task, decision 300).

    python3 -I scripts/ctcf/build_sources_config.py            # queries the portal, writes the registry once

Every accession below was chosen from the portal's experiment and file listings on 2026-10-29 (K562, GRCh38,
released): the replicate-pooled "fold change over control" bigWig and the conservative IDR thresholded peaks of
the ENCODE4 (2020) processing of each released K562 CTCF experiment, the same for one non-tagged RAD21 and the SMC3
experiment (peaks only for the other RAD21 experiments, whose signal files are 1.3-2.0 GB), and the preferred
default loop and contact-domain calls of the two K562 Hi-C experiments. Size, md5, assembly and status are copied
from each file's portal record; the script refuses a file whose record is not GRCh38 or not released. Standard
library only. Never overwrites an existing registry.
"""
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "config/ctcf_sources_v1.json"
PORTAL = "https://www.encodeproject.org"

# (accession, kind, role) -- role says what the analysis uses the file for
FILES = [
    ("ENCFF979PWH", "CTCF signal", "fold change over control, reps 1+2, ENCSR000AKO (Broad)"),
    ("ENCFF736UDR", "CTCF signal", "fold change over control, reps 1+2, ENCSR000BPJ (HAIB); the CTCF track of the ENCODE4 K562 cCREs"),
    ("ENCFF682MFJ", "CTCF signal", "fold change over control, reps 1+2, ENCSR000EGM (Stanford)"),
    ("ENCFF534ITO", "CTCF signal", "fold change over control, reps 1+2, ENCSR000DWE (UW)"),
    ("ENCFF110AJS", "CTCF signal", "fold change over control, reps 1+2+3, ENCSR000DMA (UTA)"),
    ("ENCFF769AUF", "CTCF peaks", "conservative IDR thresholded peaks, ENCSR000AKO (as notebook 10)"),
    ("ENCFF792OOT", "CTCF peaks", "conservative IDR thresholded peaks, ENCSR000BPJ (as notebook 10)"),
    ("ENCFF901CBP", "CTCF peaks", "conservative IDR thresholded peaks, ENCSR000EGM (as notebook 10)"),
    ("ENCFF778KEG", "CTCF peaks", "conservative IDR thresholded peaks, ENCSR000DWE (as notebook 10)"),
    ("ENCFF871HJT", "CTCF peaks", "conservative IDR thresholded peaks, ENCSR000DMA (as notebook 10)"),
    ("ENCFF652NKM", "RAD21 signal", "fold change over control, reps 1+2, ENCSR000BKV (HAIB, untagged)"),
    ("ENCFF960TEU", "RAD21 peaks", "conservative IDR thresholded peaks, ENCSR000BKV (HAIB, untagged)"),
    ("ENCFF872XHJ", "RAD21 peaks", "conservative IDR thresholded peaks, ENCSR000FAD (Yale, untagged)"),
    ("ENCFF439DYW", "RAD21 peaks", "conservative IDR thresholded peaks, ENCSR942XQI (Stanford, tagged RAD21)"),
    ("ENCFF057JFH", "RAD21 peaks", "conservative IDR thresholded peaks, ENCSR879KXD (Stanford, tagged RAD21)"),
    ("ENCFF469OWD", "SMC3 signal", "fold change over control, reps 1+2, ENCSR000EGW (Stanford), 2021 processing"),
    ("ENCFF289LLT", "SMC3 peaks", "conservative IDR thresholded peaks, ENCSR000EGW (Stanford), 2021 processing"),
    ("ENCFF134HIZ", "Hi-C loops", "loops, in situ Hi-C ENCSR545YBD, preferred default (2021 processing)"),
    ("ENCFF693XIL", "Hi-C loops", "loops, in situ Hi-C ENCSR545YBD, preferred default (2022 processing)"),
    ("ENCFF173VDJ", "Hi-C domains", "contact domains, in situ Hi-C ENCSR545YBD, preferred default (2021 processing)"),
    ("ENCFF271SAF", "Hi-C domains", "contact domains, in situ Hi-C ENCSR545YBD, preferred default (2022 processing)"),
    ("ENCFF256ZMD", "Hi-C loops", "loops, intact Hi-C ENCSR479XDG, preferred default"),
    ("ENCFF126GED", "Hi-C domains", "contact domains, intact Hi-C ENCSR479XDG, preferred default"),
]
LIMIT_BYTES = 5 * 10**9


def record(accession, attempts=5):
    url = f"{PORTAL}/files/{accession}/?format=json&frame=object"
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                return json.load(response)
        except Exception as error:  # portal hiccups: back off and retry
            print(f"attempt {attempt} for {accession}: {error}", file=sys.stderr, flush=True)
            time.sleep(10 * attempt)
    raise RuntimeError(f"no portal record for {accession}")


def main():
    if OUT.exists():
        sys.exit(f"{OUT} exists; the registry is written once")
    entries = []
    for accession, kind, role in FILES:
        r = record(accession)
        if r.get("assembly") != "GRCh38" or r.get("status") != "released":
            raise SystemExit(f"{accession}: assembly {r.get('assembly')}, status {r.get('status')}")
        extension = {"bigWig": "bigWig", "bed": "bed.gz", "bedpe": "bedpe.gz"}[r["file_format"]]
        entries.append({
            "accession": accession, "kind": kind, "role": role,
            "experiment": r["dataset"].strip("/").split("/")[-1],
            "file_format": r["file_format"], "file_format_type": r.get("file_format_type"),
            "output_type": r["output_type"], "assembly": r["assembly"],
            "biological_replicates": r.get("biological_replicates"), "file_size": r["file_size"],
            "md5sum": r["md5sum"], "date_created": r.get("date_created", "")[:10],
            "preferred_default": r.get("preferred_default"),
            "url": f"{PORTAL}/files/{accession}/@@download/{accession}.{extension}",
            "filename": f"{accession}.{extension}"})
        print(f"{accession} {kind:13s} {r['file_size'] / 1e6:8.1f} MB  {r['output_type']}", flush=True)
    total = sum(e["file_size"] for e in entries)
    if total > LIMIT_BYTES:
        raise SystemExit(f"total {total / 1e9:.2f} GB exceeds the task's 5 GB limit")
    registry = {
        "_about": ("Public K562 CTCF, cohesin (RAD21, SMC3) ChIP-seq and Hi-C loop/domain files of the CTCF task "
                   "(agent/ctcf/TASK.md, decision 300). Metadata copied from each file's ENCODE portal record by "
                   "scripts/ctcf/build_sources_config.py; scripts/ctcf/fetch_ctcf_k562.py downloads every file into "
                   "data/raw/ctcf_k562/ and checks size and md5. All GRCh38. Motif collections are not downloaded: "
                   "the JASPAR 2026 and HOCOMOCO 14 files of notebook 10 (cache/tf_motifs_v1/raw, sha256 in "
                   "results/runs/20260930T182114Z_nb10_motifs/download_manifest.json) are reused."),
        "retrieved": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "total_bytes": total,
        "encode_files": entries}
    OUT.write_text(json.dumps(registry, indent=1) + "\n")
    print(f"{len(entries)} files, {total / 1e9:.3f} GB -> {OUT}")


if __name__ == "__main__":
    main()
