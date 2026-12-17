"""Gene-level context features and set statistics for notebook 01.10, module M6 (decision 036).

Pure helpers, no file layout of the project: promoter sequence composition, streamed window sums (WGBS), interval labels
(ChromHMM), percentile ranks, matched resampling of gene sets in a standardised covariate space, Gene Ontology parsing
and propagation, hypergeometric (one-sided Fisher) enrichment, positional nearest-member distances, pairwise set overlaps.

Coordinates: a gene-level TSS is 1-based (GENCODE); windows passed between functions are 0-based half-open [start, end).
An enrichment computed here shows that a set is enriched for a feature; it never shows which factor controls the set.
"""
from __future__ import annotations

import gzip
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats

# GENCODE gene types counted as long non-coding (v32 merges most of them into "lncRNA"; the others are kept so that the
# rule reads the same on older releases)
NONCODING_LONG_TYPES = ("lncRNA", "lincRNA", "antisense", "processed_transcript", "sense_intronic", "sense_overlapping",
                        "bidirectional_promoter_lncRNA", "macro_lncRNA", "non_coding")
RIBOSOMAL_PATTERN = re.compile(r"^RP[LS]\d+[AXY]?$")
RIBOSOMAL_EXTRA = ("RPLP0", "RPLP1", "RPLP2", "RPSA")
CHROMHMM_CLASS = {**{s: "active_promoter" for s in ("TssA", "TssFlnk", "TssFlnkU", "TssFlnkD")},
                  **{s: "transcribed" for s in ("Tx", "TxWk")},
                  **{s: "enhancer_like" for s in ("EnhG1", "EnhG2", "EnhA1", "EnhA2", "EnhWk")},
                  **{s: "repressed" for s in ("ReprPC", "ReprPCWk", "Het", "TssBiv", "EnhBiv")},
                  **{s: "other" for s in ("ZNF/Rpts", "Quies")}}
CHROMHMM_CLASSES = ("active_promoter", "transcribed", "enhancer_like", "repressed", "other")
NO_OTHER_MEMBER_BP = 2.5e8      # nearest-member distance used when a member is alone on its chromosome (> chr1 length)


# ------------------------------------------------------------------------------------------------- gene annotation
def is_ribosomal_protein(symbol: str, gene_type: str | None) -> bool:
    """Cytosolic ribosomal-protein gene: protein coding and RPL*/RPS* (numbered, optional A/X/Y) or RPLP0-2/RPSA."""
    if gene_type != "protein_coding" or not isinstance(symbol, str):
        return False
    return bool(RIBOSOMAL_PATTERN.match(symbol)) or symbol in RIBOSOMAL_EXTRA


def annotate_names(names, tss: pd.DataFrame, alias_tiers=()) -> pd.DataFrame:
    """One GENCODE gene record per tested name: by gene_name (first row per symbol), else by Ensembl id without version
    (names such as ENSG00000238009 are genes without a symbol), else -- for symbols renamed after the annotation
    release -- through each (label, {symbol: Ensembl gene ids}) of `alias_tiers` in turn, when exactly one of those ids
    is in the annotation. Columns: matched_by, gene_id, gene_type, chrom, strand, start, end, tss; NaN where nothing
    matches ("ambiguous_alias" when an alias points at several annotated genes)."""
    first = tss.drop_duplicates("gene_name", keep="first").set_index("gene_name")
    by_id = tss.assign(gid=tss.gene_id.str.split(".").str[0]).drop_duplicates("gid", keep="first").set_index("gid")
    rows = []
    for n in names:
        r = how = None
        if n in first.index:
            r, how = first.loc[n], "symbol"
        elif str(n).startswith("ENSG") and str(n).split(".")[0] in by_id.index:
            r, how = by_id.loc[str(n).split(".")[0]], "ensembl_id"
        else:
            ambiguous = False
            for label, mapping in alias_tiers:
                ids = sorted(i for i in mapping.get(n, ()) if i in by_id.index)
                if len(ids) == 1:
                    r, how = by_id.loc[ids[0]], label
                    break
                ambiguous |= len(ids) > 1
            if r is None:
                rows.append(dict(gene=n, matched_by="ambiguous_alias" if ambiguous else "none"))
                continue
        rows.append(dict(gene=n, matched_by=how, gene_id=r.gene_id, gene_type=r.gene_type, chrom=r.chrom, strand=r.strand,
                         start=int(r.start), end=int(r.end), tss=int(r.tss)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------- sequence windows
def window_composition(seq: np.ndarray, starts0: np.ndarray, ends0: np.ndarray, min_called: int = 500):
    """CpG dinucleotides per 100 called bases and G+C fraction in each window of one chromosome (.2bit codes
    T=0, C=1, A=2, G=3, N=4). Windows with fewer than `min_called` non-N bases give NaN."""
    cpg = np.full(len(starts0), np.nan)
    gc = np.full(len(starts0), np.nan)
    for i, (s, e) in enumerate(zip(starts0, ends0)):
        s, e = max(int(s), 0), min(int(e), len(seq))
        w = seq[s:e]
        called = int((w < 4).sum())
        if called < min_called:
            continue
        gc[i] = float(((w == 1) | (w == 3)).sum()) / called
        cpg[i] = 100.0 * float(((w[:-1] == 1) & (w[1:] == 3)).sum()) / called
    return cpg, gc


class WindowSums:
    """Sums of point weights over fixed windows, filled from a stream of (chrom, position, weights) chunks.

    `windows` maps chrom -> (starts0, ends0) half-open; a point at 0-based position p falls in a window when
    start <= p < end. Each chunk is reduced with prefix sums and searchsorted, so the whole stream is never held."""

    def __init__(self, windows: dict, names: tuple[str, ...]):
        self.windows = {c: (np.asarray(s, np.int64), np.asarray(e, np.int64)) for c, (s, e) in windows.items()}
        self.sums = {c: {n: np.zeros(len(s)) for n in names} for c, (s, e) in self.windows.items()}

    def add(self, chrom: str, positions: np.ndarray, weights: dict):
        if chrom not in self.windows or len(positions) == 0:
            return
        order = np.argsort(positions, kind="stable")
        p = np.asarray(positions)[order]
        s, e = self.windows[chrom]
        lo, hi = np.searchsorted(p, s, "left"), np.searchsorted(p, e, "left")
        for name, w in weights.items():
            cum = np.concatenate([[0.0], np.cumsum(np.asarray(w, np.float64)[order])])
            self.sums[chrom][name] += cum[hi] - cum[lo]


def labels_at(starts0: np.ndarray, ends0: np.ndarray, labels: np.ndarray, positions0: np.ndarray) -> np.ndarray:
    """Label of the (sorted, non-overlapping) interval containing each 0-based position; "" where none does."""
    out = np.full(len(positions0), "", dtype=object)
    if len(starts0) == 0:
        return out
    i = np.searchsorted(starts0, positions0, "right") - 1
    ok = (i >= 0) & (positions0 < ends0[np.clip(i, 0, None)])
    out[ok] = labels[i[ok]]
    return out


# ------------------------------------------------------------------------------------------------- set statistics
def percentile_rank(values: np.ndarray) -> np.ndarray:
    """Average rank among the finite values divided by their number (in (0, 1]); NaN stays NaN."""
    values = np.asarray(values, dtype=float)
    out = np.full(len(values), np.nan)
    ok = np.isfinite(values)
    out[ok] = stats.rankdata(values[ok]) / ok.sum()
    return out


def standardise(matrix: np.ndarray) -> np.ndarray:
    """Columns centred and scaled over their finite values (the tested universe)."""
    matrix = np.asarray(matrix, dtype=float)
    mean = np.nanmean(matrix, axis=0)
    sd = np.nanstd(matrix, axis=0)
    return (matrix - mean) / np.where(sd > 0, sd, 1.0)


def neighbour_lists(Z: np.ndarray, members: np.ndarray, pool: np.ndarray, k: int, k_fallback: int):
    """For each member, the k nearest pool genes (Euclidean, standardised covariates) and a longer ordered fallback
    list; the pool must not contain members."""
    d = ((Z[members][:, None, :] - Z[pool][None, :, :]) ** 2).sum(axis=2)
    k_fallback = min(k_fallback, len(pool))
    part = np.argpartition(d, k_fallback - 1, axis=1)[:, :k_fallback]
    order = np.take_along_axis(part, np.argsort(np.take_along_axis(d, part, axis=1), axis=1), axis=1)
    ordered = pool[order]
    return ordered[:, :min(k, k_fallback)], ordered


def matched_draws(nbr: np.ndarray, fallback: np.ndarray, R: int, rng: np.random.Generator, pool: np.ndarray) -> np.ndarray:
    """R resampled sets (R x n gene indices): member j is replaced by a uniform pick among its nearest neighbours,
    members taken in a random order, no gene twice in one draw. A member whose neighbours are all taken picks among
    the unused genes of its longer fallback list, then of the whole pool."""
    n, k = nbr.shape
    out = np.empty((R, n), dtype=np.int64)
    for r in range(R):
        order = rng.permutation(n)
        pick = nbr[order, rng.integers(0, k, n)]
        _, first = np.unique(pick, return_index=True)
        clash = np.ones(n, bool)
        clash[first] = False
        if clash.any():
            used = set(pick[~clash].tolist())
            for i in np.flatnonzero(clash):
                j = order[i]
                free = [c for c in nbr[j] if c not in used]
                if not free:
                    free = [c for c in fallback[j] if c not in used] or [c for c in pool if c not in used]
                pick[i] = free[int(rng.integers(len(free)))]
                used.add(int(pick[i]))
        out[r, order] = pick
    return out


def random_draws(n: int, pool: np.ndarray, R: int, rng: np.random.Generator) -> np.ndarray:
    """R unmatched sets of n distinct pool genes."""
    return np.array([rng.choice(pool, n, replace=False) for _ in range(R)], dtype=np.int64)


def two_sided_p(observed: float, null: np.ndarray) -> float:
    """(1 + #{|null - mean(null)| >= |observed - mean(null)|}) / (1 + R)."""
    centre = null.mean()
    return float((1 + (np.abs(null - centre) >= abs(observed - centre) - 1e-12).sum()) / (1 + len(null)))


def nearest_member_distance(chrom_codes: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Distance (bp) from each gene to the nearest OTHER gene of the same set on the same chromosome;
    NO_OTHER_MEMBER_BP when it is alone there."""
    n = len(positions)
    out = np.full(n, NO_OTHER_MEMBER_BP)
    if n < 2:
        return out
    order = np.lexsort((positions, chrom_codes))
    c, p = chrom_codes[order], positions[order].astype(float)
    gap = np.diff(p)
    same = c[1:] == c[:-1]
    left = np.concatenate([[np.inf], np.where(same, gap, np.inf)])
    right = np.concatenate([np.where(same, gap, np.inf), [np.inf]])
    best = np.minimum(left, right)
    out[order] = np.where(np.isfinite(best), best, NO_OTHER_MEMBER_BP)
    return out


# ------------------------------------------------------------------------------------------------- gene sets
def read_obo(path: str | Path) -> tuple[dict, dict]:
    """Non-obsolete GO terms: {id: (name, namespace, [is_a parents])} and {alt_id: id}. Only is_a edges are kept."""
    terms, alt = {}, {}
    current = None
    with open(path) as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line.startswith("["):
                if current and current.get("id") and not current.get("obsolete"):
                    terms[current["id"]] = (current.get("name", ""), current.get("namespace", ""), current.get("is_a", []))
                    for a in current.get("alt", []):
                        alt[a] = current["id"]
                current = {} if line == "[Term]" else None
            elif current is not None and ": " in line:
                key, value = line.split(": ", 1)
                if key == "id":
                    current["id"] = value
                elif key == "name":
                    current["name"] = value
                elif key == "namespace":
                    current["namespace"] = value
                elif key == "is_a":
                    current.setdefault("is_a", []).append(value.split(" ! ")[0].split()[0])
                elif key == "alt_id":
                    current.setdefault("alt", []).append(value)
                elif key == "is_obsolete" and value.strip() == "true":
                    current["obsolete"] = True
    if current and current.get("id") and not current.get("obsolete"):
        terms[current["id"]] = (current.get("name", ""), current.get("namespace", ""), current.get("is_a", []))
        for a in current.get("alt", []):
            alt[a] = current["id"]
    return terms, alt


def go_gene_sets(obo: str | Path, gaf_gz: str | Path, universe: set) -> dict:
    """GO term -> genes of `universe`, direct annotations (qualifier not starting with NOT) propagated to all is_a
    ancestors. Returns {"BP"|"CC"|"MF": {"GO:id name": sorted symbols}} (no size filter)."""
    terms, alt = read_obo(obo)
    ancestors_of: dict[str, frozenset] = {}

    def ancestors(term):
        if term not in ancestors_of:
            out = {term}
            for parent in terms.get(term, ("", "", []))[2]:
                if parent in terms:
                    out |= ancestors(parent)
            ancestors_of[term] = frozenset(out)
        return ancestors_of[term]

    direct: dict[str, set] = {}
    with gzip.open(gaf_gz, "rt") as handle:
        for line in handle:
            if line.startswith("!"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 9 or p[3].startswith("NOT") or p[2] not in universe:
                continue
            term = alt.get(p[4], p[4])
            if term in terms:
                direct.setdefault(p[2], set()).add(term)
    members: dict[str, set] = {}
    for gene, ts in direct.items():
        for t in set().union(*(ancestors(t) for t in ts)):
            members.setdefault(t, set()).add(gene)
    short = {"biological_process": "BP", "cellular_component": "CC", "molecular_function": "MF"}
    out = {"BP": {}, "CC": {}, "MF": {}}
    for t, genes in members.items():
        name, namespace, _ = terms[t]
        if namespace in short:
            out[short[namespace]][f"{t} {name}"] = sorted(genes)
    return out


def membership_matrix(sets: dict, index: dict, min_size: int, max_size: int):
    """Sparse terms x genes 0/1 matrix of the sets with min_size..max_size members in `index` (symbol -> column)."""
    names, rows, cols = [], [], []
    for name, genes in sets.items():
        idx = sorted({index[g] for g in genes if g in index})
        if min_size <= len(idx) <= max_size:
            rows.extend([len(names)] * len(idx))
            cols.extend(idx)
            names.append(name)
    M = sparse.csr_matrix((np.ones(len(rows), np.int32), (rows, cols)), shape=(len(names), len(index)))
    return names, M


def enrichment(M: sparse.csr_matrix, names: list, members: np.ndarray, n_universe: int) -> pd.DataFrame:
    """One-sided Fisher exact test (hypergeometric upper tail) of every term against one set; universe = all columns."""
    indicator = np.zeros(M.shape[1])
    indicator[members] = 1
    k = np.asarray(M @ indicator).ravel().astype(int)
    K = np.asarray(M.sum(axis=1)).ravel().astype(int)
    n = len(members)
    p = np.where(k > 0, stats.hypergeom.sf(k - 1, n_universe, K, n), 1.0)
    expected = K * n / n_universe
    return pd.DataFrame(dict(term=names, term_size=K, overlap=k, expected=expected,
                             fold=np.divide(k, expected, out=np.zeros(len(k)), where=expected > 0), p=p))


def set_overlap(a: dict, b: dict, n_universe: int) -> dict:
    """Overlap of two signed gene sets ({gene: +1/-1}): sizes, shared, same/opposite sign, Jaccard, hypergeometric p."""
    shared = sorted(set(a) & set(b))
    same = sum(a[g] == b[g] for g in shared)
    union = len(set(a) | set(b))
    p = float(stats.hypergeom.sf(len(shared) - 1, n_universe, len(a), len(b))) if shared else 1.0
    return dict(n_a=len(a), n_b=len(b), shared=len(shared), shared_same_sign=int(same), shared_opposite_sign=len(shared) - int(same),
                jaccard=len(shared) / union if union else 0.0, expected_shared=len(a) * len(b) / n_universe, p_hypergeom=p,
                shared_genes=";".join(shared[:20]) + (";..." if len(shared) > 20 else ""))
