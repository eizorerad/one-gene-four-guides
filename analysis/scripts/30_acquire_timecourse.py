"""Acquire the timecourse and A549 objects of Zenodo 20722064 (protocol timecourse-replication-v1, part 3 stage 4).

Record-specific download URLs; size and md5 checked against the record API and against the values the protocol froze;
the authors' coverage tables copied from the pinned clone (`cache/authors_repo`, commit bcb9a68); raw files made
read-only; sha256 appended to `data/raw/CHECKSUMS.txt` and its tracked copy `docs/CHECKSUMS_raw.txt`. Idempotent: a
file already present is verified, not fetched again.

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        micromamba run -n ogfg python scripts/30_acquire_timecourse.py
"""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ogfg.manifest import sha256_file
from ogfg.run_record import RunRecord, write_json

RECORD = "20722064"
FILES = {"K562_Day4": (321226348, "6597672c4b5741afd74d2a2fd9581579"),
         "K562_Day7": (477671755, "488ee1bb006d80e7ef9224a055af1e70"),
         "K562_Day10": (859789041, "3757462a23c17466d8ec22600fce3685"),
         "A549_Day7": (1553188852, "da760a4ea01723a1d460988237de62a0")}
AUTHORS_COMMIT = "bcb9a6877fce90917ff964e30cc55e6b964e8d8d"
RAW = ROOT / "data/raw"
DEST = RAW / f"zenodo_{RECORD}"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def curl(url, dest, max_time, attempts=12):
    """Resumable transfer: a connection slower than 200 kB/s for a minute is dropped and resumed on a new one."""
    for attempt in range(1, attempts + 1):
        result = subprocess.run(["curl", "-fSL", "-C", "-", "--connect-timeout", "30", "--speed-limit", "200000",
                                 "--speed-time", "60", "--max-time", str(max_time), "-o", str(dest), url],
                                timeout=max_time + 60)
        if result.returncode == 0:
            return
        print(f"curl attempt {attempt} stopped ({result.returncode}), resuming: {url}", flush=True)
        time.sleep(min(10 * attempt, 60))
    raise RuntimeError(f"download failed: {url}")


def main():
    sources = ["scripts/30_acquire_timecourse.py", "docs/protocol/timecourse-replication-v1.md",
               "docs/decisions/020-timecourse-replication.md", "src/ogfg/run_record.py", "src/ogfg/manifest.py"]
    with RunRecord("timecourse_acquire_v1", [], sources, dict(record=RECORD, files=FILES, authors_commit=AUTHORS_COMMIT),
                   seconds=5400) as run:
        RAW.chmod(0o755)
        DEST.mkdir(exist_ok=True)
        DEST.chmod(0o755)
        record_path = DEST / "record.json"
        if not record_path.exists():
            curl(f"https://zenodo.org/api/records/{RECORD}", DEST / "record.json.part", 300, attempts=5)
            (DEST / "record.json.part").rename(record_path)
        listed = {f["key"]: f for f in json.loads(record_path.read_text())["files"]}
        observed = {}
        for name, (size, checksum) in FILES.items():
            entry = listed[f"{name}.Rds"]
            assert (entry["size"], entry["checksum"]) == (size, "md5:" + checksum), (name, entry["size"], entry["checksum"])
            dest = DEST / f"{name}.Rds"
            if not dest.exists():
                part = dest.with_name(dest.name + ".part")          # a partial file is resumed, then md5-checked
                print(f"DOWNLOAD {name}.Rds ({size:,} bytes)", flush=True)
                curl(f"https://zenodo.org/records/{RECORD}/files/{name}.Rds?download=1", part, 3600)
                part.rename(dest)
            digest = md5(dest)
            assert dest.stat().st_size == size and digest == checksum, (name, dest.stat().st_size, digest)
            observed[name] = dict(bytes=size, md5=digest)
        clone = ROOT / "cache/authors_repo"
        head = subprocess.check_output(["git", "-C", str(clone), "rev-parse", "HEAD"], text=True).strip()
        assert head == AUTHORS_COMMIT, head
        coverage = DEST / "coverage"
        coverage.mkdir(exist_ok=True)
        coverage.chmod(0o755)
        for name in FILES:
            relative = f"plot-cellcoverageperguide/CellCountsperGuide/{name}"
            committed = subprocess.check_output(["git", "-C", str(clone), "show", f"{AUTHORS_COMMIT}:{relative}"])
            target = coverage / f"{name}.csv"
            if not target.exists():
                target.write_bytes(committed)
            assert target.read_bytes() == committed, name
        paths = sorted([record_path, *(DEST / f"{n}.Rds" for n in FILES), *(coverage / f"{n}.csv" for n in FILES)])
        lines = {f"{sha256_file(p)}  ./{p.relative_to(RAW)}" for p in paths}
        for p in paths:
            p.chmod(0o444)
        listing, tracked = RAW / "CHECKSUMS.txt", ROOT / "docs/CHECKSUMS_raw.txt"
        modes = {p: p.stat().st_mode for p in (listing, tracked)}
        listing.chmod(0o644)
        tracked.chmod(0o644)
        merged = sorted(set(listing.read_text().splitlines()) | lines, key=lambda line: line.split("  ", 1)[1])
        listing.write_text("\n".join(merged) + "\n")
        shutil.copyfile(listing, tracked)                     # the tracked copy is an exact copy of the raw listing
        for p, mode in modes.items():
            p.chmod(mode)
        coverage.chmod(0o555)
        DEST.chmod(0o555)
        RAW.chmod(0o555)
        write_json(run.dir / "acquisition.json", dict(record=RECORD, urls={n: f"https://zenodo.org/records/{RECORD}/files/{n}.Rds?download=1" for n in FILES},
                                                      observed=observed, authors_commit=AUTHORS_COMMIT,
                                                      checksum_lines=sorted(lines)))
        # the raw tree is read-only, so the raw files' sha256 live in acquisition.json and CHECKSUMS.txt, not in siblings
        run.finish(dict(raw_directory=str(DEST.relative_to(ROOT)), raw_sha256=sorted(lines)))


if __name__ == "__main__":
    main()
