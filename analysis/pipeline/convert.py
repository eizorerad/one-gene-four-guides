"""Verify and unpack each original RDS once into a fresh analysis workspace."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

BASE = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("OGFG_RAW", BASE / "data/raw")).resolve()
WORK = Path(os.environ.get("OGFG_WORK", BASE / "work")).resolve()
HASH = {
    f: h
    for h, f in (
        line.split(maxsplit=1)
        for line in (BASE / "config/inputs.sha256").read_text().splitlines()
    )
}
GMT = "msigdb/h.all.v2025.1.Hs.symbols.gmt"
LINES = ["A549", "BXPC3", "HAP1", "HT29", "K562", "MCF7"]
INPUTS = {
    Path(f).stem.replace("Seurat_object_", "").replace("_Perturb_seq", ""): f
    for f in HASH
    if f.lower().endswith(".rds")
}
INTERIM = WORK / "data/interim"


def verify(key):
    path = RAW / key
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != HASH[key]:
        raise ValueError(f"Checksum failed for {key}")
    return path


def convert(name):
    start = time.monotonic()
    key = INPUTS[name]
    source = verify(key)
    gmt = verify(GMT)
    external = name in {"TGFB", "IFNG", "IFNB", "TNFA", "INS"}
    script = (
        BASE / "scripts" / ("38_convert_mixscale.R" if external else "01_convert_rds.R")
    )
    tag = dict(
        input=key,
        sha256=HASH[key],
        gmt=HASH[GMT],
        converter=hashlib.sha256(script.read_bytes()).hexdigest(),
    )
    destinations = [f"mixscale_{line}_{name}" for line in LINES] if external else [name]
    marker = INTERIM / (name + ".json")
    required = [
        "counts_csc_p.float64.bin",
        "counts_csc_x.int32.bin",
        "counts_csc_i.int32.bin",
        "genes_all.csv",
        "cells.csv",
    ]

    def complete(root):
        return all(
            (root / d / f).stat().st_size > 0 for d in destinations for f in required
        )

    if marker.exists() and json.loads(marker.read_text()) == tag and complete(INTERIM):
        print("Verified existing conversion", name, flush=True)
        return
    if any((INTERIM / d).exists() for d in destinations):
        raise FileExistsError(
            f"Incomplete or changed export for {name}. Choose an empty OGFG_WORK."
        )
    with TemporaryDirectory(dir=INTERIM, prefix=name + "-") as tmp:
        out = Path(tmp)
        args = [out, name, *LINES] if external else [out / name, gmt]
        subprocess.run(["Rscript", "--vanilla", script, source, *args], check=True)
        if not complete(out):
            raise ValueError(f"Empty export for {name}")
        for d in destinations:
            (out / d).rename(INTERIM / d)
        marker.write_text(json.dumps(tag, indent=2))
    print(f"Converted {name} in {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*")
    args = parser.parse_args()
    INTERIM.mkdir(parents=True, exist_ok=True)
    for name in args.datasets or sorted(INPUTS):
        convert(name)
