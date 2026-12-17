"""Per-guide check on the saved tables of notebooks 01.7 and 01.8: do the genes a guide moved on its own sit in
promoters that carry a near match of its spacer, more often than chance and more often than a spacer of the same
composition?

Nothing here re-scans the genome and nothing recomputes the expression response. It reads the saved tables of run
notebook01_6b (which genes moved, in which direction, in which guide), notebook01_7 (seed-based sites in ±500 bp
promoters) and notebook01_8 (NGG/NAG sites through four substitutions in ±1000 bp promoters, plus 64 + 64 shuffled
spacers per guide) and asks the same question of each version. The two versions define a site differently and were
built independently, so agreement between them is information; disagreement is reported, not averaged away.

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        micromamba run -n ogfg python scripts/72_offtarget_1_7_vs_1_8.py --run8 results/runs/<notebook01_8 run>

Choices fixed before any test was run (post hoc with respect to the data, since the owner asked after seeing
COTL1 g2): focus = guides with at least 10 genes moved by that guide alone (01.6b "private"); a verdict needs at
least 5 private decreases; direction by the sign of the 01.6b rank-sum z; the site must be at a promoter other than
the one the guide was designed for, and the gene must not be a neighbour of the target (TSS within 100 kb, the
01.5 rule); one-sided Fisher exact test per guide, Benjamini-Hochberg over the guides tested. The 01.8 site
(NGG, at most 3 substitutions) and the 01.7 site (seed intact) are the primary definitions; at most 2 and at most 4
substitutions, and one seed mismatch, are reported as sensitivities.
"""
import argparse
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import ticker  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ogfg.run_record import RunRecord, save_csv, write_json  # noqa: E402
from ogfg.sequence_scan import gencode_tss  # noqa: E402

RUN6 = "results/runs/20260929T215332Z_notebook01_6"
RUN6B = "results/runs/20261021T161329Z_notebook01_6b"
RUN7 = "results/runs/20261021T202617Z_notebook01_7"
GTF = "data/raw/annotation/gencode.v32.primary_assembly.annotation.gtf.gz"
FOCUS_MIN_PRIVATE = 10      # genes moved only by this guide
MIN_TESTABLE = 5            # private decreases needed for a verdict
MAX_MM_A = 3                # substitutions allowed for a 01.8 site (primary); 2 and 4 are sensitivities
MIN_OVERLAP = 2             # genes that must carry a site before a verdict can say "supported"
WEAK_FROM = 4               # a 01.7 site with this many substitutions or more in total is called weak
CIS_WINDOW = 100_000        # a gene this close to the target's TSS needs no second site (01.5 rule)
Q = 0.05
TAIL = 0.05


def bh(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(len(p))
    out[order] = np.minimum(ranked, 1.0)
    return out


def fisher_greater(k, moved, with_site, universe):
    """P(overlap >= k) when `moved` genes are drawn at random from `universe`, `with_site` of which carry a site."""
    table = [[k, moved - k], [with_site - k, universe - with_site - (moved - k)]]
    return float(stats.fisher_exact(table, alternative="greater")[1])


def load_moved(guides):
    hits = pd.read_csv(ROOT / RUN6B / "genes_at_q005_and_targets.csv")
    hits = hits[(hits.panel != "controls") & (hits.gene != hits.target)].copy()
    hits["guide_id"] = [guides[(t, p)] for t, p in zip(hits.target, hits.panel)]
    hits["direction"] = np.where(hits.z < 0, "down", "up")
    hits["private"] = hits.groupby(["target", "gene"]).panel.transform("nunique") == 1
    panel = pd.read_csv(ROOT / RUN6B / "panel_summary.csv")
    panel = panel[panel.panel != "controls"].set_index(["gene", "panel"])
    for (target, p), part in hits.groupby(["target", "panel"]):   # the 01.6b counts must be reproduced exactly
        row = panel.loc[(target, p)]
        assert (part.direction == "down").sum() == row.down and (part.direction == "up").sum() == row.up
        assert part.private.sum() == row.private, (target, p)
    return hits, panel


def neighbours(targets):
    """Genes whose TSS is within CIS_WINDOW of the target's TSS (the notebook 01.5 / 01.6b rule)."""
    tss = gencode_tss(ROOT / GTF).replace({"gene": {"HSPB11": "IFT25"}})
    by_gene = tss.groupby("gene").agg(chrom=("chrom", "first"), tss=("tss", "median"))
    out = {}
    for target in targets:
        chrom, position = by_gene.loc[target]
        near = by_gene[(by_gene.chrom == chrom) & ((by_gene.tss - position).abs() <= CIS_WINDOW)]
        out[target] = set(near.index) - {target}
    return out


OBSERVED, REFERENCE, INK, MUTED, GRID = "#eb6834", "#898781", "#0b0b0b", "#52514e", "#e6e5df"   # as in notebooks 01.1-01.2


def draw_figure(table, path):
    """Per guide: moved genes that sit at a candidate site, against what chance (or a shuffled spacer) gives."""
    t = table[table.testable].sort_values(["own_response", "private_down"], ascending=[False, False]).reset_index(drop=True)
    n = len(t)
    y = np.arange(n)[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 0.29 * n + 3.0), sharey=True, layout="constrained")
    panels = [("A", "01.8 sites: NGG, at most 3 substitutions, within 1 kb of a TSS",
               "against 64 shuffled spacers of equal dinucleotide content",
               t.null_dinuc_overlap_mean, t.null_dinuc_overlap_max),
              ("B", "01.7 sites: 12-nt seed intact, within 500 bp of a TSS",
               "against chance (no shuffled spacers at gene level)",
               t.B_down_expected, None)]
    for ax, (tag, title, note, centre, top) in zip(axes, panels):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        if top is not None:
            ax.hlines(y, 0, top, color=REFERENCE, linewidth=5, alpha=0.35, zorder=2)
        ax.scatter(centre, y, marker="|", s=170, color=REFERENCE, linewidths=2.2, zorder=3)
        observed = t[f"{tag}_down_overlap"]
        ax.scatter(observed, y, s=62, color=OBSERVED, edgecolors="#fcfcfb", linewidths=1.2, zorder=4)
        for xi, yi in zip(observed, y):
            if xi > 0:
                ax.annotate(f"{int(xi)}", (xi, yi), xytext=(7, -3), textcoords="offset points", fontsize=8, color=INK)
        ax.set_title(title + "\n" + note, fontsize=8.5, color=INK, loc="left")
        ax.set_xlim(-0.4, max(float(observed.max()), float(centre.max()) if top is None else float(top.max())) + 1.6)
        ax.set_xlabel("moved genes (private decreases) with a candidate site in their promoter", fontsize=8.5, color=MUTED)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        ax.tick_params(colors=MUTED, labelsize=8.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    labels = [f"{g}  ({int(m)} private decreases)" for g, m in zip(t.guide, t.private_down)]
    axes[0].set_yticks(y, labels)
    for tick, own in zip(axes[0].get_yticklabels(), t.own_response):
        tick.set_fontweight("bold" if own else "normal")
        tick.set_color(INK)
    boundary = int(t.own_response.sum())
    if 0 < boundary < n:
        for ax in axes:
            ax.axhline(y[boundary - 1] - 0.5, color=MUTED, linewidth=0.8, linestyle="--")
    axes[0].set_ylim(-0.7, n - 0.3)
    handles = [Line2D([], [], marker="o", linestyle="", color=OBSERVED, markersize=7, label="this guide: observed"),
               Line2D([], [], color=REFERENCE, linewidth=5, alpha=0.35, label="shuffled spacers, full range"),
               Line2D([], [], marker="|", linestyle="", color=REFERENCE, markersize=11, markeredgewidth=2.2,
                      label="mean of shuffles / expected by chance")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.suptitle("Do the genes a guide moved sit at its sequence matches?\n"
                 "Bold, above the dashed line: the four guides with an own response (01.6b); below: graded responses",
                 fontsize=9.5, color=INK)
    fig.savefig(path, dpi=150, facecolor="#fcfcfb")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run8", required=True)
    args = parser.parse_args()
    run8 = args.run8.rstrip("/")
    names8 = ["promoter_sites", "shared_intended_promoters", "gene_universe", "queries", "scrambled_promoter_pairs",
              "composition_null", "atlas_64_guides"]
    inputs = ([f"{RUN6}/guide_features.csv", f"{RUN6B}/genes_at_q005_and_targets.csv", f"{RUN6B}/panel_summary.csv",
               f"{RUN6B}/gene_patterns.csv", f"{RUN7}/guide_gene_pairs_with_a_site.csv", f"{RUN7}/summary.csv",
               f"{RUN7}/rank_correlations.csv", f"{run8}/correlations.csv", f"{run8}/manifest.json", GTF]
              + [f"{run8}/{n}.csv" for n in names8])
    sources = ["scripts/72_offtarget_1_7_vs_1_8.py", "src/ogfg/run_record.py", "src/ogfg/manifest.py",
               "src/ogfg/sequence_scan.py"]
    parameters = dict(run6b=RUN6B, run7=RUN7, run8=run8, focus_min_private=FOCUS_MIN_PRIVATE,
                      min_testable=MIN_TESTABLE, max_mismatches_A=MAX_MM_A, min_overlap=MIN_OVERLAP,
                      weak_from=WEAK_FROM, cis_window=CIS_WINDOW, q=Q, tail=TAIL,
                      test="one-sided Fisher exact on gene level, BH over tested guides",
                      null="01.8 dinucleotide- and mononucleotide-shuffled spacers, 64 each per guide")
    with RunRecord("offtarget_1_7_vs_1_8", inputs, sources, parameters, seconds=1200) as run:
        out = run.dir
        feat = pd.read_csv(ROOT / RUN6 / "guide_features.csv").set_index("guide_id", drop=False)
        guides = {(r.gene, r.guide): r.guide_id for r in feat.itertuples()}
        target_of = dict(zip(feat.guide_id, feat.gene))
        label_of = {r.guide_id: f"{r.gene} {r.guide}" for r in feat.itertuples()}
        hits, panel = load_moved(guides)
        near = neighbours(sorted(set(target_of.values())))
        patterns = pd.read_csv(ROOT / RUN6B / "gene_patterns.csv").set_index("gene")["pattern"]
        own_response = {}
        for gene, text in patterns.items():
            found = re.fullmatch(r"one guide \((g\d)\)", text)
            if found:
                own_response[guides[(gene, found.group(1))]] = True

        universe_table = pd.read_csv(ROOT / run8 / "gene_universe.csv")
        universe = set(universe_table.loc[universe_table.response_universe, "gene"])
        assert len(universe) == 8448 and set(hits.gene) <= universe

        # --- version 1.8: NGG sites through MAX_MM_A substitutions in ±1000 bp promoters, intended promoter removed
        sites = pd.read_csv(ROOT / run8 / "promoter_sites.csv")
        sites = sites[sites.matrix_gene.notna() & sites.matrix_gene.isin(universe)]
        shared = pd.read_csv(ROOT / run8 / "shared_intended_promoters.csv")
        key = ["guide_id", "chrom", "site_start", "strand", "pam_class", "matrix_gene"]
        sites = sites.merge(shared[key].assign(_shared=1), on=key, how="left")
        sites = sites[sites._shared.isna()].drop(columns="_shared")
        site_a = (sites[sites.pam_class == "NGG"].groupby(["guide_id", "matrix_gene"])
                  .agg(mm=("mismatches", "min"), distance=("abs_distance", "min")).reset_index())
        # --- version 1.7: seed (12 nt next to the PAM) intact, ±500 bp promoters, intended promoter removed
        pairs = pd.read_csv(ROOT / RUN7 / "guide_gene_pairs_with_a_site.csv")
        pairs = pairs[pairs.tested & (pairs.total_mm > 0)]
        pairs = pairs.merge(shared[["guide_id", "matrix_gene"]].rename(columns={"matrix_gene": "gene"})
                            .assign(_shared=1), on=["guide_id", "gene"], how="left")
        pairs = pairs[pairs._shared.isna()]
        def per_gene(frame):
            return frame.groupby(["guide_id", "gene"]).agg(total_mm=("total_mm", "min")).reset_index() \
                .rename(columns={"gene": "matrix_gene"})
        site_b, site_b1 = per_gene(pairs[pairs.seed_mm == 0]), per_gene(pairs[pairs.seed_mm <= 1])
        assert set(site_b1.matrix_gene) <= universe

        # --- 01.8's shuffled spacers: how many of this guide's private decreases does a same-composition spacer reach?
        queries = pd.read_csv(ROOT / run8 / "queries.csv")
        shuffled = pd.read_csv(ROOT / run8 / "scrambled_promoter_pairs.csv")
        shuffled = shuffled.merge(queries[queries.kind != "real"][["query", "guide_id", "kind"]], on="query")
        # The table codes the PAM as 0/1. Check 0 = NGG against 01.8's own composition-null means (gene-level rows
        # against site-level means differ by a few per cent) before relying on it.
        null_nc = pd.read_csv(ROOT / run8 / "composition_null.csv")
        probe_id = "COTL1_CGGCGGGGATGGGAGCGCGG"
        mine = shuffled[(shuffled.guide_id == probe_id) & (shuffled.kind == "dinuc")]
        assert mine["query"].nunique() == 64
        for code, pam in [(0, "NGG"), (1, "NAG")]:
            reference = null_nc[(null_nc.guide_id == probe_id) & (null_nc.kind == "dinuc") & (null_nc.scope == "promoter")
                                & (null_nc.pam_class == pam)].null_mean.iloc[0]
            assert abs((mine.pam_class_code == code).sum() / 64 / reference - 1) < 0.1, (code, pam)
        shuffled = shuffled[(shuffled.pam_class_code == 0) & (shuffled.mismatches <= MAX_MM_A)
                            & shuffled.matrix_gene.isin(universe)]

        rows, overlaps = [], []
        for gid in feat.guide_id:
            target = target_of[gid]
            mine_hits = hits[hits.guide_id == gid]
            excluded = near[target] | {target}
            moved = {d: set(mine_hits[mine_hits.private & (mine_hits.direction == d)].gene) - near[target]
                     for d in ["down", "up"]}
            n_universe = len(universe - excluded)
            p6 = panel.loc[(target, label_of[gid].split()[1])]
            row = dict(guide_id=gid, guide=label_of[gid], target=target, spacer=feat.spacer[gid], gc=feat.gc[gid],
                       own_response=bool(own_response.get(gid, False)), moved_down=int((mine_hits.direction == "down").sum()),
                       moved_up=int((mine_hits.direction == "up").sum()), shared=int(p6.shared),
                       private=int(mine_hits.private.sum()), private_down=len(moved["down"]), private_up=len(moved["up"]),
                       neighbours_removed=int(mine_hits.private.sum()) - len(moved["down"]) - len(moved["up"]))
            for tag, table, col, limit in [("A2", site_a, "mm", 2), ("A", site_a, "mm", MAX_MM_A), ("A4", site_a, "mm", 4),
                                           ("B", site_b, "total_mm", None), ("B1", site_b1, "total_mm", None)]:
                own = table[(table.guide_id == gid) & ~table.matrix_gene.isin(excluded)]
                if limit is not None:
                    own = own[own[col] <= limit]
                with_site = set(own.matrix_gene)
                primary = tag in ("A", "B")
                for d in (["down", "up"] if primary else ["down"]):
                    k = len(moved[d] & with_site)
                    row[f"{tag}_{d}_overlap"] = k
                    row[f"{tag}_{d}_expected"] = len(moved[d]) * len(with_site) / n_universe
                    row[f"{tag}_{d}_p"] = fisher_greater(k, len(moved[d]), len(with_site), n_universe) \
                        if len(moved[d]) else np.nan
                row[f"{tag}_genes_with_site"] = len(with_site)
                hit = own[own.matrix_gene.isin(moved["down"])]
                row[f"{tag}_best_mm_overlap"] = hit[col].min() if len(hit) else np.nan
                if primary:
                    for d in ["down", "up"]:
                        for r in own[own.matrix_gene.isin(moved[d])].itertuples():
                            fc = mine_hits.loc[mine_hits.gene == r.matrix_gene, "log2fc"].iloc[0]
                            overlaps.append(dict(guide=label_of[gid], guide_id=gid, version=tag, gene=r.matrix_gene,
                                                 direction=d, log2fc=fc, mismatches=getattr(r, col),
                                                 distance_to_tss=getattr(r, "distance", np.nan)))
            # shuffled spacers of the same composition: overlap with this guide's private decreases
            sub = shuffled[(shuffled.guide_id == gid) & ~shuffled.matrix_gene.isin(excluded)]
            for kind in ["dinuc", "mono"]:
                part = sub[sub.kind == kind]
                q_ids = queries[(queries.guide_id == gid) & (queries.kind == kind)]["query"]
                count = part[part.matrix_gene.isin(moved["down"])].groupby("query").size().reindex(q_ids, fill_value=0)
                size = part.groupby("query").size().reindex(q_ids, fill_value=0)
                assert len(count) == 64
                row[f"null_{kind}_overlap_mean"] = count.mean()
                row[f"null_{kind}_overlap_max"] = int(count.max())
                row[f"null_{kind}_sites_mean"] = size.mean()
                row[f"null_{kind}_tail_p"] = (1 + int((count >= row["A_down_overlap"]).sum())) / (1 + len(count))
            rows.append(row)

        table = pd.DataFrame(rows)
        table["focus"] = table.private >= FOCUS_MIN_PRIVATE
        table["testable"] = table.focus & (table.private_down >= MIN_TESTABLE)
        for version in ["A", "B"]:
            table[f"{version}_down_q"] = np.nan
            table.loc[table.testable, f"{version}_down_q"] = bh(table.loc[table.testable, f"{version}_down_p"])
        table["supported_A"] = (table.testable & (table.A_down_q < Q) & (table.A_down_overlap >= MIN_OVERLAP)
                                & (table.null_dinuc_tail_p <= TAIL))
        table["supported_B"] = table.testable & (table.B_down_q < Q) & (table.B_down_overlap >= MIN_OVERLAP)
        table["unexplained_share_A"] = 1 - table.A_down_overlap / table.private_down.replace(0, np.nan)
        table["unexplained_share_B"] = 1 - table.B_down_overlap / table.private_down.replace(0, np.nan)
        any_overlap = (table.A_down_overlap > 0) | (table.B_down_overlap > 0)
        weak_only = table.supported_B & ~table.supported_A & (table.B_best_mm_overlap >= WEAK_FROM)
        table["verdict"] = np.select(
            [~table.focus, ~table.testable, table.supported_A & table.supported_B, weak_only,
             table.supported_A | table.supported_B, any_overlap],
            ["not in focus (fewer than 10 private genes)", "untestable (fewer than 5 private decreases)",
             "supported: both versions", "weak: seed-only match, one version",
             "supported: one version, sites with at most 3 substitutions",
             "not supported: some moved genes at candidate sites, not more than chance"],
            default="not supported: no moved gene at a candidate site")

        # --- pooled over the testable guides: decreases against increases (increases are the internal control)
        pooled = []
        for label, keep in [("all testable guides", table.testable),
                            ("without COTL1 g2 and STK24 g2", table.testable & ~table.guide.isin(["COTL1 g2", "STK24 g2"]))]:
            focus = table[keep]
            for tag in ["A", "B"]:
                for d in ["down", "up"]:
                    obs, exp = focus[f"{tag}_{d}_overlap"].sum(), focus[f"{tag}_{d}_expected"].sum()
                    pooled.append(dict(set=label, version=tag, direction=d, guides=len(focus),
                                       moved=int(focus[f"private_{d}"].sum()), overlap=int(obs), expected=exp,
                                       ratio=obs / exp if exp else np.nan,
                                       poisson_p=float(stats.poisson.sf(obs - 1, exp)) if exp else np.nan))
        pooled = pd.DataFrame(pooled)
        overlap_table = pd.DataFrame(overlaps)
        overlap_table["neighbour_of_target"] = [g in near[target_of[i]] for g, i in
                                                zip(overlap_table.gene, overlap_table.guide_id)]
        assert not overlap_table.neighbour_of_target.any()      # neighbours were removed before testing

        draw_figure(table, out / "moved_genes_at_candidate_sites.png")
        save_csv(out / "per_guide_checks.csv", table)
        save_csv(out / "overlap_genes.csv", overlap_table)
        save_csv(out / "pooled_checks.csv", pooled)
        counts = {k: int(v) for k, v in table.verdict.value_counts().items()}
        write_json(out / "verdict_counts.json", counts)
        run.finish(dict(focus_guides=int(table.focus.sum()), testable_guides=int(table.testable.sum()),
                        own_response_guides=sorted(label_of[g] for g in own_response), verdicts=counts))


if __name__ == "__main__":
    main()
