"""Minimal pure-Python reader for UCSC bigWig and bigBed files (region queries only).

Both formats share one layout: a 64-byte header, a B+ tree that maps chromosome names to ids, and an R-tree
index over zlib-compressed data blocks. A query walks the R-tree, decompresses the overlapping blocks and
keeps the items that overlap the region. Coordinates are 0-based half-open, as in the files.
"""
from __future__ import annotations

import re
import struct
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

BIGWIG_MAGIC = 0x888FFC26
BIGBED_MAGIC = 0x8789F2EB
CHROM_TREE_MAGIC = 0x78CA8C91
R_TREE_MAGIC = 0x2468ACE0


class BigFile:
    """Open a bigWig or bigBed file; `kind` is "bigwig" or "bigbed"."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._file = open(self.path, "rb")
        head = self._file.read(4)
        for order in ("<", ">"):
            magic, = struct.unpack(order + "I", head)
            if magic in (BIGWIG_MAGIC, BIGBED_MAGIC):
                self.order = order
                self.kind = "bigwig" if magic == BIGWIG_MAGIC else "bigbed"
                break
        else:
            raise ValueError(f"not a bigWig or bigBed file: {path}")
        self._file.seek(0)
        (_, self.version, self.zoom_levels, self.chrom_tree_offset, self.data_offset, self.index_offset,
         self.field_count, self.defined_field_count, self.autosql_offset, self.summary_offset,
         self.uncompress_buf_size, self.extension_offset) = struct.unpack(
            self.order + "IHHQQQHHQQIQ", self._file.read(64))
        self.chroms = self._read_chrom_tree()
        self.fields = self._read_autosql() if self.kind == "bigbed" and self.autosql_offset else None

    def close(self):
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _read_chrom_tree(self) -> dict[str, tuple[int, int]]:
        f, o = self._file, self.order
        f.seek(self.chrom_tree_offset)
        magic, _, key_size, val_size, _, _ = struct.unpack(o + "IIIIQQ", f.read(32))
        if magic != CHROM_TREE_MAGIC or val_size != 8:
            raise ValueError("unexpected chromosome tree")
        chroms = {}

        def walk(offset):
            f.seek(offset)
            is_leaf, _, count = struct.unpack(o + "BBH", f.read(4))
            if is_leaf:
                for _ in range(count):
                    key = f.read(key_size).rstrip(b"\0").decode()
                    chroms[key] = struct.unpack(o + "II", f.read(8))
            else:
                children = []
                for _ in range(count):
                    f.read(key_size)
                    children.append(struct.unpack(o + "Q", f.read(8))[0])
                for child in children:
                    walk(child)

        walk(self.chrom_tree_offset + 32)
        return chroms

    def _read_autosql(self) -> list[str]:
        f = self._file
        f.seek(self.autosql_offset)
        text = b""
        while (chunk := f.read(4096)):
            if b"\0" in chunk:
                text += chunk.split(b"\0")[0]
                break
            text += chunk
        body = text.decode().split("(", 1)[1]
        return re.findall(r"^\s*\w+(?:\[\w*\])?\s+(\w+)\s*;", body, flags=re.M)

    def _leaves(self, chrom_id: int, start: int, end: int) -> list[tuple[int, int]]:
        """(offset, size) of the data blocks whose range overlaps the query."""
        f, o = self._file, self.order
        f.seek(self.index_offset)
        magic = struct.unpack(o + "I", f.read(4))[0]
        if magic != R_TREE_MAGIC:
            raise ValueError("unexpected R-tree index")
        found = []

        def overlaps(s_chrom, s_base, e_chrom, e_base):
            return (s_chrom, s_base) < (chrom_id, end) and (chrom_id, start) < (e_chrom, e_base)

        def walk(offset):
            f.seek(offset)
            is_leaf, _, count = struct.unpack(o + "BBH", f.read(4))
            if is_leaf:
                data = f.read(32 * count)
                for i in range(count):
                    s_chrom, s_base, e_chrom, e_base, position, size = struct.unpack_from(o + "IIIIQQ", data, 32 * i)
                    if overlaps(s_chrom, s_base, e_chrom, e_base):
                        found.append((position, size))
            else:
                data = f.read(24 * count)
                children = []
                for i in range(count):
                    s_chrom, s_base, e_chrom, e_base, child = struct.unpack_from(o + "IIIIQ", data, 24 * i)
                    if overlaps(s_chrom, s_base, e_chrom, e_base):
                        children.append(child)
                for child in children:
                    walk(child)

        walk(self.index_offset + 48)
        return found

    def _block(self, position: int, size: int) -> bytes:
        self._file.seek(position)
        data = self._file.read(size)
        return zlib.decompress(data) if self.uncompress_buf_size else data

    def intervals(self, chrom: str, start: int, end: int) -> pd.DataFrame:
        """bigWig items overlapping [start, end): columns start, end, value."""
        if self.kind != "bigwig":
            raise TypeError("intervals() needs a bigWig file")
        o = self.order
        chrom_id = self.chroms[chrom][0]
        starts, ends, values = [], [], []
        for position, size in self._leaves(chrom_id, start, end):
            block = self._block(position, size)
            at = 0
            while at < len(block):
                block_chrom, chrom_start, _, step, span, kind, _, count = struct.unpack_from(o + "IIIIIBBH", block, at)
                at += 24
                if kind == 1:
                    item = np.frombuffer(block, np.dtype([("s", o + "u4"), ("e", o + "u4"), ("v", o + "f4")]),
                                         count=count, offset=at)
                    at += 12 * count
                    s, e, v = item["s"], item["e"], item["v"]
                elif kind == 2:
                    item = np.frombuffer(block, np.dtype([("s", o + "u4"), ("v", o + "f4")]), count=count, offset=at)
                    at += 8 * count
                    s, e, v = item["s"], item["s"] + span, item["v"]
                elif kind == 3:
                    v = np.frombuffer(block, o + "f4", count=count, offset=at)
                    at += 4 * count
                    s = chrom_start + step * np.arange(count)
                    e = s + span
                else:
                    raise ValueError(f"unknown bigWig section type {kind}")
                keep = (e > start) & (s < end) & (block_chrom == chrom_id)
                starts.append(np.asarray(s, dtype=np.int64)[keep])
                ends.append(np.asarray(e, dtype=np.int64)[keep])
                values.append(np.asarray(v, dtype=np.float64)[keep])
        if not starts:
            return pd.DataFrame({"start": [], "end": [], "value": []})
        table = pd.DataFrame({"start": np.concatenate(starts), "end": np.concatenate(ends),
                              "value": np.concatenate(values)})
        return table.sort_values("start", ignore_index=True)

    def values(self, chrom: str, start: int, end: int, fill: float = np.nan) -> np.ndarray:
        """One value per base of [start, end); bases without an item get `fill`."""
        out = np.full(end - start, fill, dtype=np.float64)
        for s, e, v in self.intervals(chrom, start, end).itertuples(index=False):
            out[max(s, start) - start:min(e, end) - start] = v
        return out

    def entries(self, chrom: str, start: int, end: int) -> pd.DataFrame:
        """bigBed items overlapping [start, end) with every column named by the file's autoSql."""
        if self.kind != "bigbed":
            raise TypeError("entries() needs a bigBed file")
        o = self.order
        chrom_id = self.chroms[chrom][0]
        rows = []
        for position, size in self._leaves(chrom_id, start, end):
            block = self._block(position, size)
            at = 0
            while at < len(block):
                item_chrom, s, e = struct.unpack_from(o + "III", block, at)
                at += 12
                stop = block.index(b"\0", at)
                rest = block[at:stop].decode()
                at = stop + 1
                if item_chrom == chrom_id and s < end and e > start:
                    rows.append((chrom, s, e, *rest.split("\t")))
        names = (self.fields or [])[:3] or ["chrom", "chromStart", "chromEnd"]
        extra = (self.fields or [])[3:]
        width = max((len(r) for r in rows), default=len(names)) - 3
        columns = names + (extra if len(extra) == width else [f"field{i}" for i in range(width)])
        table = pd.DataFrame(rows, columns=columns[:3 + width])
        for column in table.columns[3:]:
            try:
                table[column] = pd.to_numeric(table[column])
            except (ValueError, TypeError):
                pass
        return table.sort_values("chromStart", ignore_index=True)
