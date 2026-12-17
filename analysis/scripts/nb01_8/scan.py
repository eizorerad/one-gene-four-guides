"""Prepare the expensive, reusable sequence scan; all bulk output stays on Lustre."""
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import re
import resource
import socket
import subprocess
import time
import numpy as np
import pandas as pd
from ogfg.offtarget_atlas import (sha256,chromosome_names,make_queries,promoter_mask,scan_chunk,
                                  unpack,mismatch_features,compile_scanner)
from ogfg.sequence_scan import read_2bit,gencode_tss,LETTERS
ROOT=Path(__file__).resolve().parents[2]
CACHE=ROOT/'cache/notebook01_8'
FEATURES=ROOT/'results/runs/20260929T215332Z_notebook01_6/guide_features.csv'
GTF=ROOT/'data/raw/annotation/gencode.v32.primary_assembly.annotation.gtf.gz'
GENOME=ROOT/'data/raw/genome_hg38/hg38.2bit'
RESPONSE=ROOT/'results/runs/20261021T161329Z_notebook01_6b'
PRIVATE=ROOT/'results/runs/20261021T163712Z_private_z_rank_sum'
PARAMETERS=dict(max_mismatches=4,pam_classes=['NGG','NAG'],half_width=1000,chunk_starts=10_000_000,
                shuffle_draws_per_kind=64,seed=20261021,threads=4,
                promoter_anchor='lower central base of 20-nt spacer; within inclusive +/-1000 of any v32 transcript TSS',
                score='exp(-sum mismatch weights); positions 1-8:1, 9-12:2, 13-20:3; unvalidated ranking heuristic',
                scopes='all hg38.2bit contigs; promoter union; separate per-gene associations',
                exclusions='only intended exact genomic site removed from off-target physical counts; target gene removed from response enrichment',
                limitations='no bulges; <=4 mismatches; NGG/NAG only; hg38 reference only, no K562 variants or occupancy')


def input_paths():
    paths=[FEATURES,GENOME,GTF,ROOT/'data/raw/CHECKSUMS.txt',
           ROOT/'results/runs/20260927T202534Z_notebook01_5/promoter_sites_le3mm.csv',
           RESPONSE/'genes_at_q005_and_targets.csv',RESPONSE/'panel_summary.csv',
           PRIVATE/'private_decreases_long.csv',PRIVATE/'private_comparison_per_guide.csv',
           PRIVATE/'private_site_enrichment_rank_sum.csv',ROOT/'config/protocol_v2.yml',
           ROOT/'envs/lock-2026-09-08.txt']
    paths += [ROOT/'data/interim/K562_Day14_CRISPRi'/n for n in
              ['cells.csv','genes_all.csv','counts_csc_i.int32.bin','counts_csc_p.float64.bin']]
    paths += [ROOT/'notebooks'/n for n in ['01_5_open_questions.ipynb','01_6_guide_context.ipynb','01_6b_guide_response.ipynb']]
    return paths


def verify_inputs():
    registry={}
    for line in (ROOT/'data/raw/CHECKSUMS.txt').read_text().splitlines():
        if line.strip():
            digest,name=line.split(maxsplit=1);registry[name.strip().removeprefix('./')]=digest
    checked={}; rows=[]
    for p in input_paths():
        digest=sha256(p); sibling=p.with_name(p.name+'.sha256')
        rel=str(p.relative_to(ROOT)); expected=None; method='recorded now (no upstream checksum)'
        if sibling.exists(): expected=sibling.read_text().split()[0];method='upstream sibling'
        raw=rel.removeprefix('data/raw/')
        if rel.startswith('data/raw/') and raw in registry:
            if expected is not None: assert expected==registry[raw]
            expected=registry[raw];method='raw CHECKSUMS.txt'
        if expected is not None and digest!=expected: raise ValueError(f'Input checksum mismatch: {p}')
        checked[rel]=digest;rows.append(dict(path=rel,sha256=digest,verification=method))
    return checked,pd.DataFrame(rows)


def universes():
    data=ROOT/'data/interim/K562_Day14_CRISPRi'
    meta=pd.read_csv(data/'cells.csv'); genes=pd.read_csv(data/'genes_all.csv').gene
    idx=np.memmap(data/'counts_csc_i.int32.bin',dtype='<i4',mode='r')
    ptr=np.fromfile(data/'counts_csc_p.float64.bin',dtype='<f8').astype(np.int64)
    control=np.flatnonzero(meta.is_control.to_numpy()); calibration=[]
    for k,(_,group) in enumerate(meta.loc[meta.is_control].groupby('Guide',sort=True)):
        rng=np.random.default_rng(np.random.SeedSequence([20260908,k]))
        calibration.extend(np.array_split(rng.permutation(group.index),3)[0])
    def detection(rows):
        n=np.zeros(len(genes),dtype=np.int64)
        for r in rows: np.add.at(n,idx[ptr[r]:ptr[r+1]],1)
        return n/len(rows)
    dc=detection(control); da=detection(calibration)
    targets=pd.read_csv(FEATURES).gene.unique()
    universe=pd.DataFrame(dict(gene=genes,control_detection=dc,calibration_detection=da,
                              private_universe=dc>=.05,response_universe=(da>=.05)|genes.isin(targets)))
    matrix=set(genes); rename={'HSPB11':'IFT25','ARNTL':'BMAL1','FAM49B':'CYRIB','SMIM11A':'SMIM11'}
    rows=[]
    with gzip.open(GTF,'rt') as handle:
        for line in handle:
            if line.startswith('#'): continue
            f=line.split('\t')
            if f[2]!='gene': continue
            name=re.search(r'gene_name "([^"]+)"',f[8]).group(1)
            ensembl=re.search(r'gene_id "([^"]+)"',f[8]).group(1).split('.')[0]
            mapped=rename.get(name,name)
            mapped=mapped if mapped in matrix else ensembl if ensembl in matrix else ''
            rows.append(dict(annotation_gene=name,ensembl=ensembl,matrix_gene=mapped))
    return universe,pd.DataFrame(rows).drop_duplicates()


def prepare():
    if not os.environ.get('SLURM_JOB_ID'): raise RuntimeError('Slurm allocation required')
    CACHE.mkdir(parents=True,exist_ok=True)
    checked,verification=verify_inputs()
    source_paths=[ROOT/'src/ogfg/offtarget_atlas.py',ROOT/'src/ogfg/offtarget_atlas_scan.cpp',Path(__file__).resolve()]
    source={str(p.relative_to(ROOT)):sha256(p) for p in source_paths}
    key=__import__('hashlib').sha256(json.dumps([checked,PARAMETERS,source],sort_keys=True).encode()).hexdigest()[:16]
    out=CACHE/('scan_'+key)
    if (out/'manifest.json').exists():
        m=json.loads((out/'manifest.json').read_text())
        for name,digest in m['outputs'].items(): assert sha256(out/name)==digest,(out/name)
        print('Verified reusable scan',out,flush=True);return out
    out.mkdir(exist_ok=True)
    started=time.time(); guides=pd.read_csv(FEATURES).sort_values(['gene','guide']).reset_index(drop=True)
    queries=make_queries(guides,PARAMETERS['shuffle_draws_per_kind']);queries.to_csv(out/'queries.csv',index=False)
    verification.to_csv(out/'input_verification.csv',index=False)
    universe,mapping=universes(); universe.to_csv(out/'gene_universe.csv',index=False); mapping.to_csv(out/'annotation_mapping.csv',index=False)
    tss=gencode_tss(GTF);tss.to_csv(out/'tss.csv',index=False)
    total=np.zeros((len(queries),2,5,2),dtype=np.uint64)
    hitpath=out/'all_exported_hits.csv'; first=True; coverage=[]
    for chrom in chromosome_names(GENOME):
        seq=read_2bit(GENOME,[chrom])[chrom]
        mask=promoter_mask(len(seq),tss.loc[tss.chrom==chrom,'tss'],PARAMETERS['half_width'])
        nc=0
        for start in range(0,max(0,len(seq)-22),PARAMETERS['chunk_starts']):
            stop=min(len(seq),start+PARAMETERS['chunk_starts']+22)
            counts,hits,n=scan_chunk(seq[start:stop],mask[start:stop],queries,CACHE,
                nstarts=min(PARAMETERS['chunk_starts'],len(seq)-22-start),threads=PARAMETERS['threads'])
            total+=counts;nc+=n
            if len(hits):
                hits['position0']+=start;hits.insert(1,'chrom',chrom)
                hits.sort_values(['query','position0','strand_code'],inplace=True)
                hits.to_csv(hitpath,index=False,mode='w' if first else 'a',header=first); first=False
        coverage.append(dict(chrom=chrom,bases=len(seq),pam_positions=nc,promoter_anchor_bases=int(mask.sum())))
        np.save(out/'counts_checkpoint.npy',total)
        print(f'{chrom}: {len(seq):,} bases, {nc:,} PAM sites; {time.time()-started:.1f}s',flush=True)
        del seq,mask
    np.save(out/'counts.npy',total); (out/'counts_checkpoint.npy').unlink()
    pd.DataFrame(coverage).to_csv(out/'scan_coverage.csv',index=False)
    outputs={p.name:sha256(p) for p in sorted(out.iterdir()) if p.is_file()}
    m=dict(parameters=PARAMETERS,inputs=checked,source=source,outputs=outputs,
           git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
           slurm_job_id=os.environ['SLURM_JOB_ID'],host=socket.gethostname(),
           started_utc=datetime.fromtimestamp(started,timezone.utc).isoformat(),finished_utc=datetime.now(timezone.utc).isoformat(),
           elapsed_seconds=time.time()-started,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
           compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],
           library_sha256=sha256(compile_scanner(CACHE)[1]))
    for name,digest in outputs.items(): (out/(name+'.sha256')).write_text(digest+'  '+name+'\n')
    (out/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
    (out/'manifest.json.sha256').write_text(sha256(out/'manifest.json')+'  manifest.json\n')
    print('SCAN COMPLETE',out, m['elapsed_seconds'],m['peak_rss_mib'],flush=True)
    return out

if __name__=='__main__': prepare()
