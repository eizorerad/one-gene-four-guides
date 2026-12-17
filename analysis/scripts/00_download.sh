#!/usr/bin/env bash
# Historical input sources for the main, timecourse and external analyses.
# Usage: LUSTRE_PROJECT=... bash scripts/00_download.sh
# Existing downloads are retained. Run in a dedicated scratch directory.
set -euo pipefail
ROOT=${LUSTRE_PROJECT:?set LUSTRE_PROJECT}/data/raw
REPO=$(cd "$(dirname "$0")/.." && pwd)

mkdir -p "$ROOT"/zenodo_21282294 "$ROOT"/msigdb "$ROOT"/coverage "$ROOT"/annotation "$ROOT"/authors_reference "$ROOT"/genome_hg38 "$ROOT"/regulatory_k562

fetch() {  # fetch <url> <dest> : retry with back-off (Zenodo is intermittently 403/504)
  local url=$1 dest=$2 n=0
  [ -f "$dest" ] && { echo "exists: $dest"; return 0; }
  while :; do
    n=$((n+1))
    if curl -fL --retry 3 --retry-delay 10 -C - -o "$dest.part" "$url"; then mv "$dest.part" "$dest"; echo "fetched: $dest"; return 0; fi
    [ $n -ge 8 ] && { echo "FAILED after $n attempts: $url" >&2; return 1; }
    echo "retry $n for $url in $((30*n)) s" >&2; sleep $((30*n))
  done
}

fetch "https://zenodo.org/records/21282294/files/K562_Day14_CRISPRi.Rds?download=1" "$ROOT/zenodo_21282294/K562_Day14_CRISPRi.Rds"
[ -f "$ROOT/zenodo_21282294/record.json" ] || curl -sL --max-time 120 "https://zenodo.org/api/records/21282294" -o "$ROOT/zenodo_21282294/record.json" || echo "record.json not fetched (API timeout); retry later" >&2
fetch "https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2025.1.Hs/h.all.v2025.1.Hs.symbols.gmt" "$ROOT/msigdb/h.all.v2025.1.Hs.symbols.gmt"
# Reactome (MSigDB C2 CP:REACTOME) for the alternative-representation check C (protocol alt-representation-v1, 2026-10-08)
fetch "https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2025.1.Hs/c2.cp.reactome.v2025.1.Hs.symbols.gmt" "$ROOT/msigdb/c2.cp.reactome.v2025.1.Hs.symbols.gmt"
fetch "https://raw.githubusercontent.com/ldrepano/head-to-head-CRISPRko-CRISPRi-Perturbseq/main/plot-cellcoverageperguide/CellCountsperGuide/K562_Day14_CRISPRi" "$ROOT/coverage/K562_Day14_CRISPRi.csv"
# GENCODE v32 basic annotation (matches 10x/DRAGEN GRCh38-2020-A style references; verified against the object's genes in the audit)
fetch "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_32/gencode.v32.primary_assembly.annotation.gtf.gz" "$ROOT/annotation/gencode.v32.primary_assembly.annotation.gtf.gz"

# Authors' reference tables (guide design / TSS positions / control sites), pinned to the repository's main branch on 2026-09-08
GH=https://raw.githubusercontent.com/ldrepano/head-to-head-CRISPRko-CRISPRi-Perturbseq/main
fetch "$GH/reference/CRISPRi_Cas9_CROPseqbenchmark-sgrna-designs.txt" "$ROOT/authors_reference/CRISPRi_Cas9_CROPseqbenchmark-sgrna-designs.txt"
fetch "$GH/reference/CRISPRko-CRISPRi-perturbseq-benchmark-guides.csv" "$ROOT/authors_reference/CRISPRko-CRISPRi-perturbseq-benchmark-guides.csv"
fetch "$GH/reference/genes_with_MANEselectTSS_within1kb.csv" "$ROOT/authors_reference/genes_with_MANEselectTSS_within1kb.csv"
fetch "$GH/reference/gene_locations_ensembl115.txt" "$ROOT/authors_reference/gene_locations_ensembl115.txt"
fetch "$GH/analyze-singlecelldata/Reference/intergenic_guides_with_target_site.csv" "$ROOT/authors_reference/intergenic_guides_with_target_site.csv"

# UCSC hg38 genome sequence for the promoter near-match scan in notebook 01_5 (added 2026-09-27)
UCSC=https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips
fetch "$UCSC/md5sum.txt" "$ROOT/genome_hg38/md5sum.txt"
fetch "$UCSC/hg38.2bit" "$ROOT/genome_hg38/hg38.2bit"
(cd "$ROOT/genome_hg38" && grep " hg38.2bit$" md5sum.txt | md5sum -c -)

# Public K562 regulatory data for notebook 01_6 (added 2026-09-29): ENCODE DNase / H3K4me3 / H3K27ac signal,
# RAMPAGE and CAGE TSS signal, ENCODE4 cCREs. Sizes and md5 come from config/regulatory_k562_sources.json.
python3 "$REPO/scripts/fetch_regulatory_k562.py" "$ROOT/regulatory_k562"

# Timecourse and A549 (Zenodo 20722064 = version index 0 of concept 20722063; combined CRISPRko + CRISPRi objects) for
# part 3 stage 4, protocol timecourse-replication-v1 (added 2026-10-17). The manifested acquisition is
# scripts/30_acquire_timecourse.py; this block re-creates the same files. Coverage tables pinned to the authors' commit.
mkdir -p "$ROOT/zenodo_20722064/coverage"
[ -f "$ROOT/zenodo_20722064/record.json" ] || curl -sL --max-time 300 "https://zenodo.org/api/records/20722064" -o "$ROOT/zenodo_20722064/record.json" || echo "record.json not fetched (API timeout); retry later" >&2
GHC=https://raw.githubusercontent.com/ldrepano/head-to-head-CRISPRko-CRISPRi-Perturbseq/bcb9a6877fce90917ff964e30cc55e6b964e8d8d
for f in K562_Day4 K562_Day7 K562_Day10 A549_Day7; do
  fetch "https://zenodo.org/records/20722064/files/$f.Rds?download=1" "$ROOT/zenodo_20722064/$f.Rds"
  fetch "$GHC/plot-cellcoverageperguide/CellCountsperGuide/$f" "$ROOT/zenodo_20722064/coverage/$f.csv"
done
(cd "$ROOT/zenodo_20722064" && md5sum -c - <<'MD5'
6597672c4b5741afd74d2a2fd9581579  K562_Day4.Rds
488ee1bb006d80e7ef9224a055af1e70  K562_Day7.Rds
3757462a23c17466d8ec22600fce3685  K562_Day10.Rds
da760a4ea01723a1d460988237de62a0  A549_Day7.Rds
MD5
)

# Mixscale deposit (Zenodo 10520190, CC-BY-4.0; Jiang et al., Nat Cell Biol 2025): five pathway Perturb-seq Seurat
# objects for the external-replication task, protocol external-replication-v1 (added 2026-10-18). The DE results and
# gene lists of the same record are not used and not fetched. Admitted from the reconnaissance download after md5 check.
mkdir -p "$ROOT/mixscale_10520190"
[ -f "$ROOT/mixscale_10520190/record.json" ] || curl -sL --max-time 300 "https://zenodo.org/api/records/10520190" -o "$ROOT/mixscale_10520190/record.json" || echo "record.json not fetched (API timeout); retry later" >&2
fetch "https://zenodo.org/records/10520190/files/A_readme.txt?download=1" "$ROOT/mixscale_10520190/A_readme.txt"
for p in IFNB IFNG INS TGFB TNFA; do
  fetch "https://zenodo.org/records/10520190/files/Seurat_object_${p}_Perturb_seq.rds?download=1" "$ROOT/mixscale_10520190/Seurat_object_${p}_Perturb_seq.rds"
done
(cd "$ROOT/mixscale_10520190" && md5sum -c - <<'MD5'
fcf7282fbdb5d7e2227c9af7e4962072  A_readme.txt
3eb5e7af1601bf562a5b20dea5de3dc9  Seurat_object_IFNB_Perturb_seq.rds
0fef1f14c36906e9c40e4d1c6aae6926  Seurat_object_IFNG_Perturb_seq.rds
c7b830dfcc020545c3f222cad5b13b34  Seurat_object_INS_Perturb_seq.rds
8e9b4d39a95ec5881a30be6a2df541d1  Seurat_object_TGFB_Perturb_seq.rds
60ed8bff6c749b1250f8fde9c5435c2e  Seurat_object_TNFA_Perturb_seq.rds
MD5
)

cd "$ROOT" && find . -type f ! -name CHECKSUMS.txt ! -name '*.part' ! -name '*.sha256' -exec sha256sum {} \; | sort -k2 > CHECKSUMS.txt


echo "done; checksums in $ROOT/CHECKSUMS.txt"
