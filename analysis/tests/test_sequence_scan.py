"""Checks for the promoter near-match scan on a synthetic genome."""
import struct

import numpy as np
import pandas as pd

from ogfg.sequence_scan import CODE, PromoterWindows, gencode_tss, mark_mismatches, read_2bit


def write_2bit(path, chroms):
    """Minimal version-0 .2bit writer (N blocks, no mask blocks)."""
    header = struct.pack("<IIII", 0x1A412743, 0, len(chroms), 0)
    index_size = sum(1 + len(name) + 4 for name in chroms)
    records, offset = [], 16 + index_size
    for name, seq in chroms.items():
        n_starts = [i for i, b in enumerate(seq) if b == "N" and (i == 0 or seq[i - 1] != "N")]
        n_sizes = []
        for s in n_starts:
            e = s
            while e < len(seq) and seq[e] == "N":
                e += 1
            n_sizes.append(e - s)
        codes = [CODE.get(b, 0) for b in seq] + [0] * (-len(seq) % 4)
        packed = bytes((codes[i] << 6) | (codes[i + 1] << 4) | (codes[i + 2] << 2) | codes[i + 3]
                       for i in range(0, len(codes), 4))
        rec = struct.pack("<II", len(seq), len(n_starts)) + struct.pack(f"<{len(n_starts)}I", *n_starts) \
            + struct.pack(f"<{len(n_sizes)}I", *n_sizes) + struct.pack("<I", 0) + struct.pack("<I", 0) + packed
        records.append((name, offset, rec))
        offset += len(rec)
    index = b"".join(bytes([len(n)]) + n.encode() + struct.pack("<I", o) for n, o, _ in records)
    path.write_bytes(header + index + b"".join(r for _, _, r in records))


def revcomp(s):
    return s[::-1].translate(str.maketrans("ACGT", "TGCA"))


def test_read_2bit_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    seq = "".join(rng.choice(list("ACGT"), 1001)) + "NNNN" + "ACG"
    write_2bit(tmp_path / "g.2bit", {"chrA": seq, "chrB": "GATTACA"})
    g = read_2bit(tmp_path / "g.2bit", ["chrA", "chrB"])
    back = "".join("TCAGN"[c] for c in g["chrA"])
    assert back == seq
    assert "".join("TCAGN"[c] for c in g["chrB"]) == "GATTACA"


def test_scan_finds_planted_sites_on_both_strands(tmp_path):
    rng = np.random.default_rng(1)
    background = list("".join(rng.choice(list("AT"), 3000)))  # no GG/CC, so no spurious PAMs
    spacer = "GACCTGATCGATCGTAGCAT"
    two_mm = "GACCTGATCGATCGTAGgAa".upper()
    plus_site = spacer + "TGG"
    minus_site = revcomp(two_mm + "AGG")
    seq = "".join(background)
    seq = seq[:400] + plus_site + seq[423:1800] + minus_site + seq[1823:]
    write_2bit(tmp_path / "g.2bit", {"chr1": seq})
    genome = read_2bit(tmp_path / "g.2bit", ["chr1"])
    tss = pd.DataFrame({"chrom": ["chr1", "chr1"], "tss": [450, 1850], "strand": ["+", "-"], "gene": ["ONE", "TWO"]})
    windows = PromoterWindows(tss, genome, half_width=200)
    hits = windows.scan(spacer, max_mismatches=3).set_index("gene")
    assert hits.loc["ONE", "mismatches"] == 0 and hits.loc["ONE", "strand"] == "+"
    assert hits.loc["ONE", "site_start"] == 401
    assert hits.loc["TWO", "mismatches"] == 2 and hits.loc["TWO", "strand"] == "-"
    assert hits.loc["TWO", "protospacer"] == two_mm
    assert mark_mismatches(spacer, two_mm) == "GACCTGATCGATCGTAGcAt"
    assert windows.scan(spacer, max_mismatches=1).gene.tolist() == ["ONE"]


def test_gencode_tss_uses_strand(tmp_path):
    import gzip
    lines = ['chr1\tX\ttranscript\t100\t200\t.\t+\t.\tgene_name "P";\n',
             'chr1\tX\ttranscript\t300\t400\t.\t-\t.\tgene_name "M";\n',
             'chr1\tX\texon\t100\t150\t.\t+\t.\tgene_name "P";\n']
    with gzip.open(tmp_path / "a.gtf.gz", "wt") as handle:
        handle.writelines(["#header\n"] + lines)
    tss = gencode_tss(tmp_path / "a.gtf.gz").set_index("gene")
    assert tss.loc["P", "tss"] == 100 and tss.loc["M", "tss"] == 400
