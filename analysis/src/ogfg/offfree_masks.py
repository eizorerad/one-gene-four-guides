"""Gene masks for the off-target-free task (decision 400): which genes a level removes, and the matched controls.

Nothing here decides a stringency, a PAM set or a scope: every rule is a parameter, so the choices the plan's review
(consultation 401) may change are made by the caller and recorded in its run manifest. The module only builds gene
sets and the programme membership that follows from them.

Three kinds of mask, kept apart because they answer different questions (decision 400 §1):

* **site masks** — genes whose promoter holds a predicted match of *this* spacer (part ii of a response);
* **locus masks** — the intended site's own promoter partners and the target's neighbours (part iii; shared by all
  guides of a gene, so a consensus across guides does not remove them);
* **matched control masks** — gene sets of the same size and composition that are *not* attached to the true spacer:
  the sites of composition-matched shuffled spacers, and random genes matched on detection decile. A masked quantity
  differs from its unmasked twin both because genes were removed and because *these* genes were removed; only the
  second is the question, so every masked reading is reported against these controls.

A mask is a `dict[str, frozenset[str]]`: the key is a guide id (per-guide masks) or a target name (union masks).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

K562_PAMS = ("NGG", "NAG")


def site_pairs(sites: pd.DataFrame, max_mismatches: int, pams=K562_PAMS, *, drop_target=True,
               drop_intended=True, guide_column="guide_id", gene_column="matrix_gene") -> pd.DataFrame:
    """The (guide, gene) pairs of a promoter-site table at or below `max_mismatches`, for the given PAM classes.

    Expects the columns of `results/runs/*_notebook01_8/promoter_sites.csv`: `pam_class`, `mismatches`, `is_target`
    and `intended_physical`. `drop_target` removes the spacer's own target gene; `drop_intended` removes the genes
    whose promoter window holds the *intended* site itself — they are a locus-level effect, not off-target, and belong
    in a locus mask (`locus_mask`), not in a site mask.
    """
    for column in (guide_column, gene_column, "pam_class", "mismatches"):
        if column not in sites.columns:
            raise ValueError(f"the site table has no column {column!r}")
    keep = sites.mismatches.le(max_mismatches) & sites.pam_class.isin(list(pams))
    if drop_target:
        keep &= ~sites.is_target.astype(bool)
    if drop_intended:
        keep &= ~sites.intended_physical.astype(bool)
    out = sites.loc[keep, [guide_column, gene_column, "mismatches", "pam_class"]]
    return (out.groupby([guide_column, gene_column], as_index=False)
               .agg(mismatches=("mismatches", "min"), pam_class=("pam_class", "first")))


def mask_from_pairs(pairs: pd.DataFrame, *, guide_column="guide_id", gene_column="matrix_gene",
                    restrict_to=None) -> dict[str, frozenset[str]]:
    """Per-guide mask from a pair table, optionally restricted to a gene universe (e.g. the measurable members)."""
    universe = None if restrict_to is None else set(restrict_to)
    out: dict[str, set[str]] = {}
    for guide, gene in zip(pairs[guide_column], pairs[gene_column]):
        if universe is None or gene in universe:
            out.setdefault(str(guide), set()).add(str(gene))
    return {g: frozenset(v) for g, v in out.items()}


def union_mask(per_guide: dict[str, frozenset[str]], target_of) -> dict[str, frozenset[str]]:
    """The union over a target's guides, keyed by target (decision 400 §4: all guides of a unit share one mask).

    `target_of` maps a guide id to its target, or is a callable. The union is what the analysis uses wherever guides of
    one gene are compared in one coordinate system: a per-guide mask would give each guide its own programme
    definition, which is itself a guide-specific shift and would manufacture the effect under test.
    """
    pick = target_of if callable(target_of) else target_of.__getitem__
    out: dict[str, set[str]] = {}
    for guide, genes in per_guide.items():
        out.setdefault(str(pick(guide)), set()).update(genes)
    return {t: frozenset(v) for t, v in out.items()}


def locus_mask(sites: pd.DataFrame, tss: pd.DataFrame, targets, window_bp: int, *,
               gene_column="matrix_gene", include_partners=True) -> dict[str, frozenset[str]]:
    """Per target: the genes of its locus — the promoter partners of the *intended* site and every gene whose TSS lies
    within `window_bp` of the target's TSS.

    `tss` is indexed by gene with columns `chrom` and `tss` (the median GENCODE TSS, as notebook 01.5 and 01.6b use).
    The target itself is never in its own mask (it is already excluded from every programme score).
    """
    if not {"chrom", "tss"} <= set(tss.columns):
        raise ValueError("tss needs the columns chrom and tss, indexed by gene")
    out: dict[str, set[str]] = {t: set() for t in targets}
    if include_partners:
        intended = sites.loc[sites.intended_physical.astype(bool) & ~sites.is_target.astype(bool)]
        for guide, gene in zip(intended.guide_id, intended[gene_column]):
            target = str(guide).split("_")[0]
            if target in out:
                out[target].add(str(gene))
    for target in out:
        if target not in tss.index:
            continue
        chrom, position = tss.loc[target, "chrom"], float(tss.loc[target, "tss"])
        near = tss.loc[(tss.chrom == chrom) & ((tss.tss - position).abs() <= window_bp)]
        out[target].update(str(g) for g in near.index if g != target)
    return {t: frozenset(v - {t}) for t, v in out.items()}


def detection_deciles(detection: pd.Series, n_bins: int = 10) -> pd.Series:
    """Bin of every gene by its calibration detection, bins holding equal numbers of genes (ties kept together)."""
    ranks = detection.rank(method="average") / (len(detection) + 1)
    return pd.Series(np.minimum((ranks * n_bins).astype(int), n_bins - 1), index=detection.index)


def membership_multiplicity(hallmark: dict[str, set[str]], genes) -> pd.Series:
    """How many programmes each gene belongs to (0 for a gene in none)."""
    counts = {g: 0 for g in genes}
    for members in hallmark.values():
        for g in members:
            if g in counts:
                counts[g] += 1
    return pd.Series(counts, dtype=int)


def matching_strata(detection: pd.Series, multiplicity: pd.Series | None = None, *, n_bins: int = 10,
                    multiplicity_bins=(0, 1, 2, 4, 8, 10 ** 6)) -> pd.Series:
    """The label a control gene must share with the gene it replaces (decision 400 Amendment 1 §B.5).

    Detection decile alone leaves "which genes" confounded with how the removed genes sit in the programmes: deleting
    five genes inside one small programme is not the same as five scattered ones. The label therefore joins the
    detection decile with a bucket of the gene's **programme-membership multiplicity**; matching the joint histogram
    matches the realised programme coverage closely, and the realised coverage is reported beside it rather than
    assumed.
    """
    bins = detection_deciles(detection, n_bins).astype(str)
    if multiplicity is None:
        return bins.rename("stratum")
    m = multiplicity.reindex(detection.index).fillna(0).to_numpy()
    bucket = np.digitize(m, np.asarray(multiplicity_bins[1:-1]), right=False)
    return pd.Series([f"d{b}:m{k}" for b, k in zip(bins.to_numpy(), bucket)],
                     index=detection.index, name="stratum")


def matched_masks_by_strata(mask: frozenset[str] | set[str], strata: pd.Series, draws: int,
                            rng: np.random.Generator, *, exclude=()) -> list[frozenset[str]]:
    """`draws` random gene sets matched to `mask` in size and in the composition of `strata`.

    Drawn without replacement inside each stratum, from `strata`'s index minus `mask` and `exclude`. A stratum with too
    few candidates raises: a silently smaller control mask would make the comparison look conservative when it is not.
    """
    mask = {g for g in mask if g in strata.index}
    forbidden = set(mask) | set(exclude)
    want = strata.loc[sorted(mask)].value_counts().to_dict()
    pools = {s: np.array(sorted(set(strata.index[strata == s]) - forbidden)) for s in want}
    for s, n in want.items():
        if len(pools[s]) < n:
            raise ValueError(f"stratum {s}: {n} genes wanted, {len(pools[s])} available")
    out = []
    for _ in range(int(draws)):
        picked: set[str] = set()
        for s, n in want.items():
            picked.update(rng.choice(pools[s], n, replace=False).tolist())
        out.append(frozenset(picked))
    return out


def matched_random_masks(mask: frozenset[str] | set[str], detection: pd.Series, draws: int,
                         rng: np.random.Generator, *, n_bins: int = 10,
                         exclude=()) -> list[frozenset[str]]:
    """`draws` random gene sets matched to `mask` in size and detection decile (the detection-only matching)."""
    return matched_masks_by_strata(mask, detection_deciles(detection, n_bins), draws, rng, exclude=exclude)


def assign_matching_levels(mask: frozenset[str] | set[str], ladder: list[pd.Series], *, exclude=()) -> dict[str, int]:
    """The finest level of `ladder` (index 0 finest) at which each masked gene can still be matched.

    A gene that is alone in its finest cell has no replacement there — with a strict rule its whole mask would lose its
    control reference, which in this panel happens only for STK24 and would remove the very gene that carries most of
    the predicted off-target. So the cell is **demoted as a whole** to the next, coarser level, and the level actually
    used is reported per gene (decision 400 Amendment 2). A gene the coarsest level cannot match raises.
    """
    mask = [g for g in sorted(mask) if g in ladder[0].index]
    forbidden = set(mask) | set(exclude)
    level = {g: 0 for g in mask}
    for depth, strata in enumerate(ladder):
        here = [g for g in mask if level[g] == depth]
        if not here:
            continue
        wanted = pd.Series(strata.loc[here]).value_counts().to_dict()
        for cell, n in wanted.items():
            available = int((strata == cell).sum() - sum(1 for g in forbidden if strata.get(g, None) == cell))
            if available >= n:
                continue
            if depth + 1 >= len(ladder):
                raise ValueError(f"cell {cell}: {n} genes wanted, {available} available at the coarsest level")
            for g in here:
                if strata[g] == cell:
                    level[g] = depth + 1
    return level


def matched_masks_laddered(mask: frozenset[str] | set[str], ladder: list[pd.Series], draws: int,
                           rng: np.random.Generator, *, exclude=()) -> tuple[list[frozenset[str]], dict[str, int]]:
    """`draws` control masks under the fallback ladder, with the level used for each gene.

    Genes are drawn without replacement inside the cell of the level assigned to them, and a draw never repeats a gene
    (a gene demoted to a coarse level could otherwise be drawn twice through two cells).
    """
    levels = assign_matching_levels(mask, ladder, exclude=exclude)
    groups: dict[tuple[int, object], int] = {}
    for gene, depth in levels.items():
        groups[(depth, ladder[depth][gene])] = groups.get((depth, ladder[depth][gene]), 0) + 1
    forbidden = set(levels) | set(exclude)
    out = []
    for _ in range(int(draws)):
        picked: set[str] = set()
        for (depth, cell), n in groups.items():
            strata = ladder[depth]
            pool = [g for g in strata.index[strata == cell] if g not in forbidden and g not in picked]
            if len(pool) < n:
                raise ValueError(f"cell {cell} at level {depth}: {n} wanted, {len(pool)} available in this draw")
            picked.update(rng.choice(np.array(sorted(pool)), n, replace=False).tolist())
        out.append(frozenset(picked))
    return out, levels


def coverage_profile(mask: frozenset[str] | set[str], hallmark: dict[str, set[str]], measurable=None) -> dict:
    """What a mask removes in programme terms: programmes touched, the largest share taken from one programme, and the
    total member slots removed. Reported for the true mask and for the control draws, so the matching is shown, not
    claimed."""
    genes = set(mask) if measurable is None else set(mask) & set(measurable)
    touched, slots, worst = 0, 0, 0.0
    for members in hallmark.values():
        here = members & genes
        if not here:
            continue
        touched += 1
        slots += len(here)
        size = len(members if measurable is None else members & set(measurable))
        if size:
            worst = max(worst, len(here) / size)
    return dict(genes=len(genes), programmes_touched=touched, member_slots=slots, largest_share=worst)


def shuffle_site_masks(shuffles: pd.DataFrame, guide: str, *, guide_column="guide_id", gene_column="matrix_gene",
                       draw_column="draw", restrict_to=None, kind=None, kind_column="kind") -> dict[int, frozenset[str]]:
    """Per shuffle draw, the site genes of one spacer's composition-matched shuffles: the scan's own matched control.

    These masks remove a gene set produced by the same scanner from a sequence of the same composition that is **not**
    the true spacer, which is the reference the plan reads every masked change against.
    """
    rows = shuffles.loc[shuffles[guide_column].astype(str) == str(guide)]
    if kind is not None:
        rows = rows.loc[rows[kind_column] == kind]
    universe = None if restrict_to is None else set(restrict_to)
    out: dict[int, set[str]] = {}
    for draw, gene in zip(rows[draw_column], rows[gene_column]):
        if universe is None or gene in universe:
            out.setdefault(int(draw), set()).add(str(gene))
    return {d: frozenset(v) for d, v in sorted(out.items())}


def programme_members(hallmark: dict[str, set[str]], measurable, drop=(), min_genes: int = 10):
    """(names, members): the programmes retained after removing `drop`, and the sorted member genes of each.

    `measurable` is the gene universe (detected often enough to be scored); `drop` the mask plus whatever else the
    variant excludes (the target). A programme is kept while it still has `min_genes` members — the same floor the
    project's scoring uses, so a masked rebuild cannot silently change what a programme means.
    """
    universe = set(measurable) - set(drop)
    names, members = [], []
    for name in sorted(hallmark):
        kept = sorted(hallmark[name] & universe)
        if len(kept) >= min_genes:
            names.append(name)
            members.append(kept)
    return names, members


def mask_report(mask: dict[str, frozenset[str]], measurable, pairs: pd.DataFrame | None = None, *,
                gene_column="matrix_gene", key_name="target") -> pd.DataFrame:
    """One row per key: how many genes the mask removes, how many of them are measurable, and the site classes.

    Every masked number in this task is reported beside these counts: a quantity that barely moves under a mask that
    removed two of several thousand measured genes says something about the scanner's reach, not about biology.
    """
    universe = set(measurable)
    rows = []
    for key, genes in sorted(mask.items()):
        row = {key_name: key, "genes": len(genes), "genes_measurable": len(set(genes) & universe)}
        if pairs is not None and len(pairs):
            sub = pairs.loc[pairs[gene_column].isin(list(genes))]
            for k in sorted(sub.mismatches.unique()):
                row[f"mm{int(k)}"] = int((sub.mismatches == k).sum())
        rows.append(row)
    return pd.DataFrame(rows).fillna(0)
