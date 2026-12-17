"""Public spacer identity and exact target-promoter mapping for TASK Stage B.

No expression or chromatin is read. Coordinates follow script 23. Exact
target-locus hits are not a test of genome-wide uniqueness or off-targets.
"""
from __future__ import annotations

import itertools
from pathlib import Path, PurePosixPath
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .guide_context import offset_from_tss
from .sequence_scan import CODE, COMPLEMENT, LETTERS

NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
PRIMARY = {f"chr{i}" for i in range(1, 23)} | {"chrX", "chrY"}
CANDIDATE_COLUMNS = ["gene", "guide", "chrom", "strand", "spacer_start", "spacer_end",
                     "pam_start", "pam_end", "cut_position", "spacer", "pam", "hg38_spacer_pam"]


def xlsx_sheets(path: Path, names: list[str]) -> dict[str, list[list[str]]]:
    """Read only named XLSX sheets with stdlib; no macros, formulas or external links executed."""
    with ZipFile(path) as z:
        strings = []
        if "xl/sharedStrings.xml" in z.namelist():
            strings = ["".join(t.text or "" for t in si.findall(".//s:t", NS))
                       for si in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        targets = {r.attrib["Id"]: r.attrib["Target"] for r in
                   ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
        sheets = {s.attrib["name"]: targets[s.attrib[REL]] for s in
                  ET.fromstring(z.read("xl/workbook.xml")).findall("s:sheets/s:sheet", NS)}
        result = {}
        for name in names:
            target = sheets[name]
            member = target.lstrip("/") if target.startswith("/") else str(PurePosixPath("xl") / target)
            rows = []
            for row in ET.fromstring(z.read(member)).findall("s:sheetData/s:row", NS):
                values = {}
                for c in row.findall("s:c", NS):
                    if c.find("s:f", NS) is not None:
                        raise ValueError(f"Formula in identity sheet {name}: {c.attrib['r']}")
                    col = 0
                    for letter in re.match(r"[A-Z]+", c.attrib["r"]).group():
                        col = 26 * col + ord(letter) - 64
                    v = c.find("s:v", NS)
                    text = "" if v is None else (v.text or "")
                    if c.get("t") == "s":
                        text = strings[int(text)]
                    elif c.get("t") == "inlineStr":
                        text = "".join(t.text or "" for t in c.findall(".//s:t", NS))
                    values[col - 1] = text.strip()
                rows.append([values.get(k, "") for k in range(max(values, default=-1) + 1)])
            result[name] = rows
    return result


def read_spacers(path: Path, sheets: dict) -> pd.DataFrame:
    tables = xlsx_sheets(path, list(sheets.values()))
    rows = []
    for pathway, sheet in sheets.items():
        if pathway == "target_inventory":
            continue
        data = tables[sheet]
        header = next(i for i, r in enumerate(data) if r[:3] == ["gRNA Sequence", "Target Gene", "gRNA Name"])
        for r in data[header + 1:]:
            if not any(r):
                continue
            spacer, gene, guide = r[:3]
            if not re.fullmatch("[ACGT]{20}", spacer):
                raise ValueError(f"Non-20mer in {sheet}: {guide} {spacer}")
            if not re.fullmatch(re.escape(gene) + r"g\d+", guide):
                raise ValueError(f"Unexpected guide/target label: {guide} {gene}")
            rows.append(dict(pathway=pathway, gene=gene, guide=guide, spacer=spacer,
                             source_sheet=sheet, is_nt=gene == "NT"))
    table = pd.DataFrame(rows)
    if table.duplicated(["pathway", "guide"]).any():
        raise ValueError("Duplicate guide label within pathway")
    if table.groupby("guide").spacer.nunique().gt(1).any():
        raise ValueError("Guide label changes sequence between pathway libraries")
    targeting = table.loc[~table.is_nt]
    assert targeting.groupby(["pathway", "gene"]).guide.nunique().eq(3).all()
    assert targeting.guide.str.extract(r"g(\d+)$")[0].isin(["1", "2", "3"]).all()
    inventory = tables[sheets["target_inventory"]]
    header = next(i for i, r in enumerate(inventory) if r[:2] == ["Target Gene", "Pathway"])
    expected = {(r[1], r[0]) for r in inventory[header + 1:] if any(r)}
    observed = set(map(tuple, targeting[["pathway", "gene"]].drop_duplicates().to_numpy()))
    # The publisher's inventory can disagree with its actual reagent tables.
    # Preserve literal names and differences rather than silently applying aliases.
    table.attrs["inventory"] = sorted(expected)
    table.attrs["inventory_only"] = sorted(expected - observed)
    table.attrs["spacers_only"] = sorted(observed - expected)
    return table


def catalogue_membership(guides: pd.DataFrame, path: Path) -> pd.DataFrame:
    cat = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    lookup = cat.groupby("Barcode Sequence").agg({"Annotated Gene Symbol": lambda x: "|".join(sorted(set(x))),
                                                "Annotated Gene ID": lambda x: "|".join(sorted(set(x)))})
    out = guides.merge(lookup, how="left", left_on="spacer", right_index=True, validate="many_to_one")
    out = out.rename(columns={"Annotated Gene Symbol": "dolcetto_symbols", "Annotated Gene ID": "dolcetto_entrez"})
    out["catalogue_state"] = ["absent" if pd.isna(s) else
                              ("exact_target" if g in s.split("|") else "different_symbol")
                              for g, s in zip(out.gene, out.dolcetto_symbols)]
    return out


def merged_windows(tss, half_width: int, chromosome_size: int) -> list[tuple[int, int]]:
    """Zero-based half-open windows around 1-based TSSs; merge to avoid duplicate hits."""
    intervals = sorted((max(0, int(t) - 1 - half_width), min(chromosome_size, int(t) + half_width)) for t in tss)
    merged = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return [tuple(x) for x in merged]


def exact_sites(sequence: np.ndarray, windows, spacer: str) -> list[dict]:
    """All exact 20mer+NGG sites in target-TSS windows, either strand, using the hg38 reader's codes."""
    query = np.array([CODE[c] for c in spacer], dtype=np.uint8)
    if len(query) != 20:
        raise ValueError("Expected an unmodified 20-nt spacer")
    rows = []
    for lo, hi in windows:
        local = sequence[lo:hi].tobytes()
        for strand, pattern in [("+", query), ("-", COMPLEMENT[query[::-1]])]:
            needle = pattern.tobytes()
            offset = local.find(needle)
            while offset >= 0:
                a, b = lo + offset, lo + offset + 20
                pam_ok = b + 3 <= hi and np.all(sequence[b + 1:b + 3] == CODE["G"]) if strand == "+" else \
                         a - 3 >= lo and np.all(sequence[a - 3:a - 1] == CODE["C"])
                if pam_ok:
                    ps, pe = (b, b + 3) if strand == "+" else (a - 3, a)
                    footprint = sequence[min(a, ps):max(b, pe)]
                    oriented = footprint if strand == "+" else COMPLEMENT[footprint[::-1]]
                    text = "".join(LETTERS[oriented])
                    if text[:20] != spacer or text[-2:] != "GG":
                        raise AssertionError("Exact spacer/PAM reconstruction failed")
                    rows.append(dict(strand=strand, spacer_start=a + 1, spacer_end=b,
                        pam_start=ps + 1, pam_end=pe, cut_position=a + (18 if strand == "+" else 4),
                        spacer=spacer, pam=text[20:], hg38_spacer_pam=text))
                offset = local.find(needle, offset + 1)
    # Merged windows should already remove duplicates; explicit identity guards the interface.
    assert len({(r["spacer_start"], r["strand"]) for r in rows}) == len(rows)
    return rows


def common_tss(cuts, gene_strand: str, tss) -> dict:
    """One annotation reference for all breaks. The span never depends on which common TSS is selected."""
    cuts = np.asarray(cuts, dtype=int)
    choices = np.sort(np.unique(np.asarray(tss, dtype=int)))
    all_offsets = np.array([offset_from_tss(c, gene_strand, choices) for c in cuts])
    k = int(np.abs(np.median(all_offsets, axis=0)).argmin())
    offsets = all_offsets[:, k]
    span = int(np.ptp(offsets))
    assert span == int(np.ptp(cuts)) and np.all(np.ptp(all_offsets, axis=0) == span)
    return dict(tss=int(choices[k]), offsets=offsets, span_bp=span,
                common_tss_within_1kb=bool(np.any(np.abs(all_offsets).max(axis=0) <= 1000)),
                all_offsets=all_offsets, tss_choices=choices)


def own_three_spans(own: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for gene, group in own.groupby("gene", sort=True):
        for indices in itertools.combinations(group.index, 3):
            chosen = group.loc[list(indices)]
            rows.append(dict(gene=gene, guides="|".join(chosen.guide), span_bp=int(np.ptp(chosen.cut_tss_offset))))
    return pd.DataFrame(rows)


def closure_components(spans: pd.Series, own_median: float, own_q75: float) -> dict:
    """Sufficient closure with unknown spans treated as unbounded, never as zero.

    Quantiles use NumPy's default linear interpolation. +inf is only internal;
    an unbounded upper quantile is serialized as null with its component false.
    """
    values = spans.to_numpy(dtype=float)
    known = values[np.isfinite(values)]
    worst = np.sort(np.where(np.isfinite(values), values, np.inf))
    # Avoid NumPy's inf-inf interpolation; calculate the two endpoint weights literally.
    def upper(q):
        if not len(worst):
            return None
        x = q * (len(worst) - 1)
        a, b = int(np.floor(x)), int(np.ceil(x))
        if not np.isfinite(worst[b]):
            return None
        return float(worst[a] + (x - a) * (worst[b] - worst[a]))
    median, q75 = upper(0.5), upper(0.75)
    components = dict(median_no_broader=median is not None and median <= own_median,
                      q75_no_broader=q75 is not None and q75 <= own_q75,
                      majority_within_90=int((known <= 90).sum()) > len(values) / 2)
    return dict(total_genes=len(values), known_genes=len(known), unavailable_genes=len(values) - len(known),
                worst_case_median_bp=median, worst_case_q75_bp=q75, genes_within_90=int((known <= 90).sum()),
                own_median_bp=float(own_median), own_q75_bp=float(own_q75),
                **components, closes=all(components.values()))


def describe_spans(values):
    values = np.asarray(values, dtype=float)
    return {name: float(np.quantile(values, q)) if len(values) else None for name, q in
            [("min", 0), ("q25", .25), ("median", .5), ("q75", .75), ("q90", .9), ("max", 1)]}


def gate_components(values, total, own):
    """Expose both resolved-only and worst-case components; failure never opens C."""
    values = np.asarray(values, dtype=float)
    if total < len(values) or total < 1 or not np.isfinite(values).all():
        raise ValueError("Invalid full gene denominator / known spans")
    components = closure_components(pd.Series([*values, *([np.nan] * (total - len(values)))]),
                                    own["median"], own["q75"])
    desc = describe_spans(values)
    flags = dict(resolved_median_no_larger=desc["median"] is not None and desc["median"] <= own["median"],
                 resolved_q75_no_larger=desc["q75"] is not None and desc["q75"] <= own["q75"],
                 upper_median_no_larger=components["median_no_broader"],
                 upper_q75_no_larger=components["q75_no_broader"],
                 majority_within_90=components["majority_within_90"])
    return dict(total_genes=total, resolved_concordant=len(values), unknown_genes=total - len(values),
                within_90=components["genes_within_90"], **desc,
                upper_median=components["worst_case_median_bp"], upper_q75=components["worst_case_q75_bp"],
                upper_median_unbounded=components["worst_case_median_bp"] is None,
                upper_q75_unbounded=components["worst_case_q75_bp"] is None,
                **flags, sufficient_closure=all(flags.values()))


def oriented_site(sequence, lo, hi, strand):
    footprint = sequence[int(lo) - 1:int(hi)]
    return "".join(LETTERS[footprint if strand == "+" else COMPLEMENT[footprint[::-1]]])


def exact_target_hits(spacer, tss, genome, half_width=10000):
    """Existing exact scanner, applied only to the named gene's merged TSS windows."""
    if not re.fullmatch("[ACGT]{20}", spacer):
        return []
    chroms = sorted(set(tss.chrom))
    if len(chroms) != 1:
        raise ValueError("Mixed target loci are unavailable")
    chrom = chroms[0]
    windows = merged_windows(tss.tss, half_width, len(genome[chrom]))
    hits = exact_sites(genome[chrom], windows, spacer)
    return [dict(chrom=chrom, site_start=min(h["spacer_start"], h["pam_start"]),
                 crispick_cut_position=h["cut_position"], **h) for h in hits]
