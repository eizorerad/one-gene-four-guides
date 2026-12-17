"""Checks for the pure-Python bigWig/bigBed reader on files written by a minimal writer (all section types,
both byte orders, a two-level R-tree) and, when present, on the real ENCODE files against saved UCSC API values."""
import json
import os
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

from ogfg.bigwig import BIGBED_MAGIC, BIGWIG_MAGIC, BigFile

REPO = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("OGFG_RAW", REPO / "data/raw")) / "regulatory_k562"


def write_big(path, chroms, blocks, kind="bigwig", order="<", autosql=None, compress=True, per_leaf=2):
    """Write a minimal bigWig/bigBed. `blocks` = [(chrom, start, end, payload)] sorted by position, where the
    payload is the block content before compression; the R-tree gets internal nodes above leaves of `per_leaf`."""
    ids = {name: i for i, name in enumerate(chroms)}
    key_size = max(len(n) for n in chroms)
    header_size = 64 + (40 if kind == "bigwig" else 0)
    autosql_bytes = (autosql.encode() + b"\0") if autosql else b""
    autosql_offset = header_size if autosql else 0
    tree_offset = header_size + len(autosql_bytes)
    leaf_size = 4 + len(chroms) * (key_size + 8)
    tree = struct.pack(order + "IIIIQQ", 0x78CA8C91, 256, key_size, 8, len(chroms), 0)
    tree += struct.pack(order + "BBH", 1, 0, len(chroms))
    for name, i in ids.items():
        tree += name.encode().ljust(key_size, b"\0") + struct.pack(order + "II", i, chroms[name])
    data_offset = tree_offset + len(tree)
    packed, cursor = [], data_offset + 8
    for chrom, start, end, payload in blocks:
        raw = zlib.compress(payload) if compress else payload
        packed.append((ids[chrom], start, end, cursor, len(raw), raw))
        cursor += len(raw)
    data = struct.pack(order + "Q", len(blocks)) + b"".join(p[-1] for p in packed)
    index_offset = data_offset + len(data)
    leaves = [packed[i:i + per_leaf] for i in range(0, len(packed), per_leaf)]
    leaf_bytes_size = [4 + 32 * len(group) for group in leaves]
    root_offset = index_offset + 48
    if len(leaves) == 1:
        nodes = b"".join(struct.pack(order + "IIIIQQ", c, s, c, e, off, size) for c, s, e, off, size, _ in leaves[0])
        nodes = struct.pack(order + "BBH", 1, 0, len(leaves[0])) + nodes
    else:
        first = root_offset + 4 + 24 * len(leaves)
        offsets = [first + sum(leaf_bytes_size[:i]) for i in range(len(leaves))]
        nodes = struct.pack(order + "BBH", 0, 0, len(leaves))
        for group, off in zip(leaves, offsets):
            nodes += struct.pack(order + "IIIIQ", group[0][0], group[0][1], group[-1][0], group[-1][2], off)
        for group in leaves:
            nodes += struct.pack(order + "BBH", 1, 0, len(group))
            for c, s, e, off, size, _ in group:
                nodes += struct.pack(order + "IIIIQQ", c, s, c, e, off, size)
    rtree = struct.pack(order + "IIQIIIIQII", 0x2468ACE0, 256, len(blocks), packed[0][0], packed[0][1],
                        packed[-1][0], packed[-1][2], index_offset, len(blocks), 0)
    magic = BIGWIG_MAGIC if kind == "bigwig" else BIGBED_MAGIC
    header = struct.pack(order + "IHHQQQHHQQIQ", magic, 4, 0, tree_offset, data_offset, index_offset,
                         3 if kind == "bigbed" else 0, 3 if kind == "bigbed" else 0, autosql_offset, 0,
                         (len(max((p[3] for p in blocks), key=len)) + 100) if compress else 0, 0)
    body = header + (b"\0" * 40 if kind == "bigwig" else b"") + autosql_bytes + tree + data + rtree + nodes
    Path(path).write_bytes(body)


def section(order, chrom_id, start, end, kind, step=0, span=1, items=()):
    head = struct.pack(order + "IIIIIBBH", chrom_id, start, end, step, span, kind, 0, len(items))
    if kind == 1:
        return head + b"".join(struct.pack(order + "IIf", s, e, v) for s, e, v in items)
    if kind == 2:
        return head + b"".join(struct.pack(order + "If", s, v) for s, v in items)
    return head + b"".join(struct.pack(order + "f", v) for v in items)


@pytest.mark.parametrize("order", ["<", ">"])
@pytest.mark.parametrize("compress", [True, False])
def test_bigwig_all_section_types_and_two_level_index(tmp_path, order, compress):
    blocks = [
        ("chr1", 0, 30, section(order, 0, 0, 30, 1, items=[(0, 10, 1.0), (10, 20, 2.5), (25, 30, 4.0)])),
        ("chr1", 30, 60, section(order, 0, 30, 60, 2, span=5, items=[(30, 7.0), (40, 8.0)])),
        ("chr1", 60, 80, section(order, 0, 60, 80, 3, step=5, span=5, items=[1.5, 2.5, 3.5, 4.5])),
        ("chr2", 0, 20, section(order, 1, 0, 20, 1, items=[(5, 15, 9.0)])),
        ("chr2", 100, 120, section(order, 1, 100, 120, 1, items=[(100, 120, -1.0)])),
    ]
    write_big(tmp_path / "t.bw", {"chr1": 1000, "chr2": 500}, blocks, order=order, compress=compress)
    with BigFile(tmp_path / "t.bw") as bw:
        assert bw.kind == "bigwig" and bw.chroms == {"chr1": (0, 1000), "chr2": (1, 500)}
        v = bw.values("chr1", 0, 80)
        expected = np.full(80, np.nan)
        expected[0:10], expected[10:20], expected[25:30] = 1.0, 2.5, 4.0
        expected[30:35], expected[40:45] = 7.0, 8.0
        expected[60:65], expected[65:70], expected[70:75], expected[75:80] = 1.5, 2.5, 3.5, 4.5
        np.testing.assert_allclose(v, expected.astype(np.float32).astype(float), equal_nan=True)
        # a window that crosses block and leaf boundaries and clips items at both ends
        w = bw.values("chr1", 8, 72)
        np.testing.assert_allclose(w, expected[8:72].astype(np.float32).astype(float), equal_nan=True)
        c2 = bw.values("chr2", 0, 30)
        assert np.isnan(c2[:5]).all() and (c2[5:15] == 9.0).all() and np.isnan(c2[15:]).all()
        assert (bw.values("chr2", 100, 120) == -1.0).all()
        assert bw.intervals("chr2", 20, 100).empty
        assert bw.values("chr1", 500, 510, fill=0.0).sum() == 0.0


def test_bigbed_entries_and_autosql(tmp_path):
    autosql = ('table demo\n"demo"\n   (\n   string chrom;      "c"\n   uint   chromStart; "s"\n'
               '   uint   chromEnd;   "e"\n   string name;       "n"\n   char[1] strand;    "st"\n   float  score2;     "f"\n   )\n')

    def payload(rows, chrom_id):
        return b"".join(struct.pack("<III", chrom_id, s, e) + rest.encode() + b"\0" for s, e, rest in rows)

    blocks = [("chr1", 10, 90, payload([(10, 20, "a\t+\t1.5"), (40, 60, "b\t-\t2"), (80, 90, "c\t+\t3.25")], 0)),
              ("chr1", 200, 300, payload([(200, 250, "d\t+\t4"), (260, 300, "e\t-\t5")], 0))]
    write_big(tmp_path / "t.bb", {"chr1": 1000}, blocks, kind="bigbed", autosql=autosql)
    with BigFile(tmp_path / "t.bb") as bb:
        assert bb.kind == "bigbed" and bb.fields == ["chrom", "chromStart", "chromEnd", "name", "strand", "score2"]
        t = bb.entries("chr1", 15, 85)
        assert t.name.tolist() == ["a", "b", "c"] and t.chromStart.tolist() == [10, 40, 80]
        assert t.score2.tolist() == [1.5, 2.0, 3.25] and t.strand.tolist() == ["+", "-", "+"]
        assert bb.entries("chr1", 100, 199).empty
        assert bb.entries("chr1", 250, 260).empty  # gap between d and e
        assert bb.entries("chr1", 250, 261).name.tolist() == ["e"]


def test_reader_rejects_wrong_type(tmp_path):
    (tmp_path / "x.bw").write_bytes(b"not a big file at all")
    with pytest.raises(ValueError):
        BigFile(tmp_path / "x.bw")


UCSC_FIXTURE = REPO / "tests/fixtures/ucsc_api_k562_windows.json"


def test_real_encode_files_match_saved_ucsc_api_values():
    """The K562 signal read from the ENCODE bigWigs equals what the UCSC API served for the same windows."""
    fixture = json.loads(UCSC_FIXTURE.read_text())
    checked = 0
    for entry in fixture["windows"]:
        path = RAW / f"{entry['accession']}.bigWig"
        if not path.exists():
            pytest.skip(f"raw file not downloaded: {path.name}")
        with BigFile(path) as bw:
            got = bw.intervals(entry["chrom"], entry["start"], entry["end"])
        got["start"], got["end"] = got.start.clip(lower=entry["start"]), got.end.clip(upper=entry["end"])
        want = entry["intervals"]
        assert len(got) == len(want), (entry["accession"], len(got), len(want))
        np.testing.assert_array_equal(got.start.to_numpy(), [w["start"] for w in want])
        np.testing.assert_array_equal(got.end.to_numpy(), [w["end"] for w in want])
        np.testing.assert_allclose(got.value.to_numpy(), [w["value"] for w in want], rtol=1e-5, atol=1e-4)  # the API rounds to 4 decimals
        checked += 1
    assert checked >= 3
