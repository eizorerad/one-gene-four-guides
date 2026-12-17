#!/usr/bin/env python3
"""Download the public K562 regulatory files of notebook 01.6 into one raw directory (idempotent).

    python3 scripts/fetch_regulatory_k562.py "$LUSTRE_PROJECT/data/raw/regulatory_k562"

The registry `config/regulatory_k562_sources.json` lists every file. ENCODE files are checked against the
size and md5 of their portal record; the two UCSC cCRE files carry no published checksum, so their size is
checked and the sha256 goes into `data/raw/CHECKSUMS.txt`. Existing files are never overwritten. Uses only the
standard library so that `scripts/00_download.sh` can call it from any Python 3.
"""
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

REGISTRY = Path(__file__).resolve().parents[1] / "config/regulatory_k562_sources.json"


def digest(path, algorithm):
    h = hashlib.new(algorithm)
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def download(url, dest, attempts=6):
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as response, open(part, "wb") as handle:
                while block := response.read(1 << 22):
                    handle.write(block)
            part.rename(dest)
            return
        except Exception as error:  # network hiccups: back off and retry
            print(f"attempt {attempt} failed for {url}: {error}", file=sys.stderr, flush=True)
            time.sleep(20 * attempt)
    raise RuntimeError(f"download failed after {attempts} attempts: {url}")


def main(target):
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    registry = json.loads(REGISTRY.read_text())
    for item in registry["encode_files"]:
        dest = target / item["filename"]
        if dest.exists():
            print(f"exists: {dest.name}", flush=True)
        else:
            print(f"fetching {dest.name} ({item['file_size'] / 1e6:.0f} MB)", flush=True)
            download(item["url"], dest)
        assert dest.stat().st_size == item["file_size"], f"size differs: {dest.name}"
        assert digest(dest, "md5") == item["md5sum"], f"md5 differs: {dest.name}"
    for item in registry["ucsc_files"]:
        dest = target / item["name"]
        if dest.exists():
            print(f"exists: {dest.name}", flush=True)
        else:
            print(f"fetching {dest.name} ({item['file_size'] / 1e6:.0f} MB)", flush=True)
            download(item["url"], dest)
        assert dest.stat().st_size == item["file_size"], f"size differs: {dest.name}"
    (target / "sources.json").write_text(REGISTRY.read_text())
    print(f"{len(registry['encode_files']) + len(registry['ucsc_files'])} files verified in {target}")


if __name__ == "__main__":
    main(sys.argv[1])
