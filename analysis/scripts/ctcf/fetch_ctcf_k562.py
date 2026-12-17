#!/usr/bin/env python3
"""Download the CTCF task's public K562 files into data/raw/ctcf_k562/ (idempotent; decision 300).

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        micromamba run -n ogfg python scripts/ctcf/fetch_ctcf_k562.py      # inside a Slurm job (fetch.sbatch)

The pattern of `scripts/fetch_regulatory_k562.py` and `scripts/76_acquire_nb01_10_resources.py`: the registry
`config/ctcf_sources_v1.json` lists every file with its portal size and md5; each file is fetched once to a `.part`
name and renamed, then checked against both; an existing file is verified, never overwritten. The files are made
read-only and their sha256 merged into `data/raw/CHECKSUMS.txt` and its tracked copy `docs/CHECKSUMS_raw.txt`
(union of lines, so other sessions' lines are kept). Run `<UTC>_ct_fetch`.
"""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ogfg.manifest import sha256_file
from ogfg.run_record import RunRecord, write_json

REGISTRY = "config/ctcf_sources_v1.json"
RAW = ROOT / "data/raw"
DEST = RAW / "ctcf_k562"
LIMIT_BYTES = 5 * 10**9


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def download(url, dest, attempts=6):
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=300) as response, open(part, "wb") as handle:
                while block := response.read(1 << 22):
                    handle.write(block)
            part.rename(dest)
            return
        except Exception as error:  # network hiccups: back off and retry
            print(f"attempt {attempt} failed for {url}: {error}", file=sys.stderr, flush=True)
            time.sleep(30 * attempt)
    raise RuntimeError(f"download failed after {attempts} attempts: {url}")


def main():
    registry = json.loads((ROOT / REGISTRY).read_text())
    files = registry["encode_files"]
    assert sum(f["file_size"] for f in files) <= LIMIT_BYTES
    sources = ["scripts/ctcf/fetch_ctcf_k562.py", "scripts/ctcf/build_sources_config.py", REGISTRY,
               "src/ogfg/run_record.py", "src/ogfg/manifest.py"]
    with RunRecord("ct_fetch", [], sources, dict(registry=REGISTRY, accessions=[f["accession"] for f in files],
                                                 retrieved=registry["retrieved"]), seconds=3 * 3600) as run:
        modes = {RAW: RAW.stat().st_mode}
        RAW.chmod(0o755)
        try:
            DEST.mkdir(exist_ok=True)
            DEST.chmod(0o755)
            paths, report = [], []
            for item in files:
                dest = DEST / item["filename"]
                if dest.exists():
                    print(f"exists: {dest.name}", flush=True)
                else:
                    print(f"fetching {dest.name} ({item['file_size'] / 1e6:.1f} MB)", flush=True)
                    download(item["url"], dest)
                size, digest = dest.stat().st_size, md5(dest)
                assert size == item["file_size"], f"size differs: {dest.name} {size} != {item['file_size']}"
                assert digest == item["md5sum"], f"md5 differs: {dest.name}"
                dest.chmod(0o444)
                paths.append(dest)
                report.append(dict(accession=item["accession"], kind=item["kind"], file=str(dest.relative_to(ROOT)),
                                   bytes=size, md5=digest, sha256=sha256_file(dest), experiment=item["experiment"]))
            (DEST / "sources.json").exists() or (DEST / "sources.json").write_text((ROOT / REGISTRY).read_text())
            (DEST / "sources.json").chmod(0o444)
            paths.append(DEST / "sources.json")
            lines = {f"{sha256_file(p)}  ./{p.relative_to(RAW)}" for p in paths}
            listing, tracked = RAW / "CHECKSUMS.txt", ROOT / "docs/CHECKSUMS_raw.txt"
            for p in (listing, tracked):
                modes[p] = p.stat().st_mode
                p.chmod(0o644)
            merged = sorted(set(listing.read_text().splitlines()) | set(tracked.read_text().splitlines()) | lines,
                            key=lambda line: line.split("  ", 1)[1])
            listing.write_text("\n".join(merged) + "\n")
            shutil.copyfile(listing, tracked)
            DEST.chmod(0o555)
        finally:
            for p, mode in modes.items():
                p.chmod(mode)
        write_json(run.dir / "acquisition.json", dict(files=report, checksum_lines=sorted(lines),
                                                      total_bytes=sum(r["bytes"] for r in report)))
        run.finish(dict(raw_directory=str(DEST.relative_to(ROOT)), n_files=len(report)))


if __name__ == "__main__":
    main()
