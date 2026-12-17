<!-- intro -->
# Guide off-target atlas: composition, sequence and measured response

The question is whether COTL1 g2's GC-rich sequence explains its unusual response. This is an **independent, post hoc exploratory analysis**, requested after that response was known. The table below keeps every guide, including quiet guides. A candidate DNA match is not evidence that dCas9 occupied it.

Read in order: full sequences → candidate sites → composition-matched null → measured decreases and increases → every guide's detailed page. Russian is the main copy; this English copy runs the same calculation.
<!-- method -->
## What is searched, and what a count means

The saved parameter table specifies the mismatch budget, both PAM classes, promoter window, seeds and resource bounds. Both DNA strands and every contig in the provided reference are searched. Candidate generation is exhaustive: a spacer divided into disjoint blocks must have an exact block when the total substitutions stay within the chosen budget; full Hamming distances then verify candidates. Overlapping chunks own disjoint genomic starts. Ambiguous bases are excluded, soft masking is ignored.

**NGG and NAG remain separate.** NAG is a weaker alternative PAM and its count is not equivalent to an NGG count. Genome scope counts unique physical sites; promoter scope is the union of windows around all annotated transcript starts, anchored at the spacer's lower central genomic base. A site associated with overlapping genes counts once physically but can appear under several genes. The exact intended coordinate is removed from off-target counts; its row remains flagged in the full site file.

Coordinates are one-based inclusive. `spacer_start/end` locate the spacer; site coordinates span spacer plus PAM. Sequences are printed in spacer orientation, also for reverse-strand sites. `kd` is the measured target log-ratio with the previous notebook's interval; more negative means stronger repression. `offset` retains the design-TSS convention of the source table.

The longest GC run means consecutive bases drawn from G or C; the adjacent column separately records a G-only or C-only homopolymer. CpG counts adjacent CG pairs. None of these descriptors is itself a binding assay.

**Limits:** no insertions/deletions (bulges), a finite substitution budget, a fixed PAM set and reference DNA only. K562 is aneuploid and its variants are absent. All counts are lower bounds; no site found does not mean no off-target. Promoter proximity makes repression plausible but is not necessary or sufficient for every possible regulatory effect.
<!-- composition -->
## Does GC explain the site burden?

A raw GC–count correlation is expected because promoters are GC/CpG rich. The first table reports Spearman correlation across guides. `within_gene` instead correlates global ranks after removing their gene means, asking whether a gene's relatively GC-rich guides have more sites. Its intervals resample entire target genes. The effective units are the selected genes printed in the table, not independent guides or cells; intervals are conditional on this panel.

A stronger test compares each observed spacer against its **own** composition null. Mononucleotide permutations preserve every base count. A separate exact dinucleotide shuffle preserves every adjacent pair and both endpoints. Null sequences are scanned with identical settings. Repeated draws and identity permutations are valid and their counts are shown. The designed exact site is removed only from the real guide, so the comparison measures other sequence matches rather than crediting design success.

`excess` is observed minus mean null count; `log2_excess` uses a unit pseudocount. The shaded ranges are empirical null ranges, not biological confidence intervals. `empirical_tail` is an upper-tail Monte Carlo rank with its binomial Monte Carlo interval. Its finite resolution and the many comparisons preclude a discovery claim. A positive raw GC association can coexist with no unusual count for a particular sequence.
<!-- response -->
## Are promoter matches followed by a measured response?

For each guide and each tested gene, classify the best promoter match **separately by PAM**. Compare the fraction with a measured decrease or increase in each class, including the no-site class. The intended target transcript is excluded. The saved experiment's rank-sum/BH calls are reused; private decreases come from the rank-sum re-test against sibling guides. The tables distinguish the original private cut from its BH alternative and the earlier enrichment cut.

The gene universes are reconstructed from immutable matrix indices, using the saved analyses' control-detection filters. GENCODE names map to matrix symbols or Ensembl IDs; the mapping and unmapped genes are saved. The old-scan bridge reproduces the prior enrichment before expanding the window and mismatch budget. These changes occur together, so their separate causal contributions are not identified.

Intervals resample target-gene clusters. A zero-event bootstrap can collapse to zero; it does **not** exclude rare effects. Cell-based significance ranks within this capture: it is not independent biological replication. Site classes and moved genes share regulatory and expression structure, so these rates are descriptive associations.

The scrambled control carries the same response labels through the same site and gene-universe pipeline. It can find chance overlaps; demanding literally no overlap would be an invalid negative-control expectation. Its gene-cluster intervals and shuffle ranges quantify different uncertainties. Neither composition matching nor enrichment establishes occupancy or direct repression.
<!-- extra -->
## What else is supported, and what remains unexplained?

Distance to the closest annotated TSS tests whether the association concentrates in plausible promoter positions. Its intervals use the same gene clusters; alternative TSS choice and chromatin accessibility remain unresolved. Seed-GC and CpG correlations are reported with intervals as composition sensitivity analyses. They are correlated predictors, tested post hoc, and cannot identify an independent mechanism.

The mismatch profile numbers positions from the spacer's distal end toward the PAM. The highlighted region is the seed proxy. Site ranking uses a deliberately transparent weighted mismatch penalty, with larger proximal weights, then exponentiates its negative. It is **an unvalidated ordering heuristic**, not a binding probability or a published cutting score. PAM classes remain separate; no activity conversion is fitted.

The response-coverage plot asks how many measured decreases have a site in either searched PAM class. This is a yes/no coverage question, not a merged PAM site count. Most unexplained responses, if present in the saved table, remain in the main result rather than being assigned to off-target binding.
<!-- conclusion -->
## How to read the detailed guide pages

Every guide below has its complete sequence, raw burden, composition null, strongest ranked genome and promoter candidates, and measured-response coverage. Visible site lists are previews, separately for each PAM; **the CSV files contain every qualifying site and every mismatch position**, including guides with no displayed alternatives. Table links are collected at the end. On reverse-strand sites the full sequence reads in spacer orientation.

The defensible conclusion is conditional: sequence-level promiscuity, composition-adjusted excess and transcriptional association are different claims. GC alone does not prove that COTL1 g2 bound or silenced another promoter. Specific supported candidates can motivate an occupancy assay or independent-guide validation. Dose, cell state, indirect downstream responses, inaccessible DNA and unsearched sequence changes remain alternatives.
<!-- sources -->
## Sources and reproducibility

Inputs are the guide-feature run, raw hg38 reference and GENCODE annotation, the earlier promoter scan, the measured guide-response run and the private rank-sum re-test specified in the task. Every supplied checksum is verified; inputs without a prior checksum are explicitly marked. No other in-progress off-target version was read or reused. The run manifest pins source hashes, the environment lock, upstream protocol, resources and all output checksums. The runner executes both language copies and requires byte-identical CSV and PNG outputs.

Biological rationale: [Hsu et al., DNA targeting specificity of RNA-guided Cas9 nucleases](https://doi.org/10.1038/nbt.2647), and [Gilbert et al., Genome-scale CRISPR-mediated control of gene repression and activation](https://doi.org/10.1016/j.cell.2014.09.029). These primary studies motivate seed/PAM and promoter context; neither calibrates the heuristic ranking or proves a mechanism in this capture. Full-text retrieval through PMC was blocked during this session; the indexed abstracts and existing project references support this limited rationale.

The full-reference tables include alternate and random contigs as separate reference records. These are not extra independent copies of a K562 chromosome; a parallel primary-chromosome site count is included in the atlas. The lower-bound statement refers to the searched sequence configurations, not a calibrated count of distinct occupied loci in this cell line.

A shared-promoter caveat is kept visible. The original response table includes an intended site when it lies in a neighbouring gene's promoter; that can reflect local KRAB repression without binding another position. The separate `distinct_sites` sensitivity excludes the intended physical coordinate before classifying each guide–gene pair, and the scrambled response comparison uses this stricter definition on both real and shuffled spacers. The all-association table preserves the declared bridge analysis. Detailed off-target previews exclude the intended coordinate; the full promoter file retains its flag. The TSS-distance table also has a distinct-site counterpart.
