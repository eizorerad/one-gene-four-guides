"""Rebuild all atlas tables/figures from the verified exhaustive scan and saved responses."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import resource
import shutil
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ogfg.offtarget_atlas import (sha256,unpack,mismatch_features,sequence_features,
                                  bootstrap_correlation,PAMS,SEED)
from ogfg.sequence_scan import read_2bit,LETTERS,COMPLEMENT
from scan import ROOT,FEATURES,GENOME,RESPONSE,PRIVATE,PARAMETERS


def save(frame,out,name):
    frame.to_csv(out/(name+'.csv'),index=False,float_format='%.12g')
    return frame


def ci_rate(n,d,groups=16,seed=SEED+91):
    n=np.asarray(n,dtype=float);d=np.asarray(d,dtype=float)
    rng=np.random.default_rng(seed);ix=rng.integers(len(n),size=(2000,len(n)))
    den=d[ix].sum(axis=1);num=n[ix].sum(axis=1)
    boot=np.divide(num,den,out=np.full(len(den),np.nan),where=den>0)
    valid=np.isfinite(boot)
    return dict(events=int(n.sum()),pairs=int(d.sum()),rate=float(n.sum()/d.sum()) if d.sum() else np.nan,
                low=float(np.nanquantile(boot,.025)) if valid.any() else np.nan,
                high=float(np.nanquantile(boot,.975)) if valid.any() else np.nan,
                clusters_with_pairs=int((d>0).sum()),valid_bootstraps=int(valid.sum()),
                interval_note='degenerate at zero; does not exclude rare events' if n.sum()==0 else 'conditional gene-cluster percentile bootstrap')


def prepare_response(universe,guides):
    measured=pd.read_csv(RESPONSE/'genes_at_q005_and_targets.csv')
    private=pd.read_csv(PRIVATE/'private_decreases_long.csv')
    summary=pd.read_csv(RESPONSE/'panel_summary.csv')
    privsummary=pd.read_csv(PRIVATE/'private_comparison_per_guide.csv')
    domains={};events={}
    for r in guides.itertuples():
        main=set(universe.loc[universe.response_universe,'gene'])-{r.gene}
        priv=set(universe.loc[universe.private_universe,'gene'])-{r.gene}
        f=measured.loc[(measured.target==r.gene)&(measured.panel==r.guide)&(measured.gene!=r.gene)]
        f=f.loc[f.log10q<np.log10(.05)]
        down=set(f.loc[f.z<0,'gene']);up=set(f.loc[f.z>0,'gene'])
        s=summary.loc[(summary.gene==r.gene)&(summary.panel==r.guide)].iloc[0]
        assert len(down)==s.down and len(up)==s.up
        p=private.loc[private.Guide==r.guide_id]
        z5=set(p.loc[p.rs_z < -5,'gene']);bh=set(p.loc[(p.rs_z<0)&(p.rs_log10q<np.log10(.05)),'gene'])
        z4=set(p.loc[p.rs_z < -4,'gene'])
        ps=privsummary.loc[privsummary.Guide==r.guide_id].iloc[0]
        assert len(priv)==ps.genes_tested
        assert len(z5)==ps['ranksum_z_below_-5'] and len(bh)==ps.ranksum_bh_down
        for kind,domain,moved in [('response_down',main,down),('response_up',main,up),
                                  ('private_z5_down',priv,z5),('private_bh_down',priv,bh),('private_z4_down',priv,z4)]:
            assert moved<=domain,(r.guide_id,kind,moved-domain)
            domains[kind,r.guide_id]=domain;events[kind,r.guide_id]=moved
    return domains,events


def annotate(scan,out):
    queries=pd.read_csv(scan/'queries.csv'); tss=pd.read_csv(scan/'tss.csv')
    guides=pd.read_csv(FEATURES).sort_values(['gene','guide']).reset_index(drop=True)
    intended={i:(r.chrom,min(r.spacer_start,r.pam_start),r.strand) for i,r in enumerate(guides.itertuples())}
    intended_by_guide={r.guide_id:intended[i] for i,r in enumerate(guides.itertuples())}
    mapping=pd.read_csv(scan/'annotation_mapping.csv').fillna('')
    lookup=mapping.groupby('annotation_gene').matrix_gene.agg(lambda s:';'.join(sorted(set(s)-{''}))).to_dict()
    bychr={}
    for chrom, group in tss.groupby('chrom'):
        group=group.sort_values(['tss','gene'])
        bychr[chrom]=(group.tss.to_numpy()-1,group.gene.to_numpy(),group.strand.to_numpy())
    query_rows=list(queries.itertuples(index=False))
    sites=[];assoc=[];null_pairs=[]
    for block in pd.read_csv(scan/'all_exported_hits.csv',chunksize=100_000):
        for r in block.itertuples(index=False):
            qr=query_rows[int(r.query)]
            anchor=int(r.position0)+(9 if r.strand_code==0 else 12)
            if qr.kind=='real':
                sp=unpack(r.word); feats=mismatch_features(qr.spacer,sp)
                sites.append(dict(query=int(r.query),guide_id=qr.guide_id,chrom=r.chrom,site_start=int(r.position0)+1,
                                  site_end=int(r.position0)+23,strand='+' if r.strand_code==0 else '-',
                                  pam_class=PAMS[int(r.pam_class_code)],mismatches=int(r.mismatches),protospacer=sp,
                                  anchor0=anchor,promoter_union=bool(r.promoter_union),**feats))
            if not r.promoter_union: continue
            g=bychr.get(r.chrom)
            if g is None: continue
            positions, gene_names, strands=g
            a=np.searchsorted(positions,anchor-1000,'left');b=np.searchsorted(positions,anchor+1000,'right')
            chosen={}
            for ti in range(a,b):
                name=gene_names[ti]; nearest=int(positions[ti])+1
                dist=(anchor-int(positions[ti]))*(1 if strands[ti]=='+' else -1)
                old=chosen.get(name)
                if old is None or (abs(dist),nearest) < (abs(old[0]),old[1]): chosen[name]=(dist,nearest)
            for gene,(dist,nearest) in chosen.items():
                mapped=lookup.get(gene,''); names=mapped.split(';') if mapped else ['']
                # Mapping is one-to-one in this input; fail rather than silently multiply ambiguous IDs.
                assert len(names)==1,(gene,mapped)
                if qr.kind=='real':
                    assoc.append(dict(query=int(r.query),guide_id=qr.guide_id,chrom=r.chrom,site_start=int(r.position0)+1,
                                      strand='+' if r.strand_code==0 else '-',pam_class=PAMS[int(r.pam_class_code)],
                                      mismatches=int(r.mismatches),annotation_gene=gene,matrix_gene=names[0],
                                      tss=nearest,signed_distance=dist,abs_distance=abs(dist),
                                      **mismatch_features(qr.spacer,unpack(r.word))))
                elif names[0]:
                    # The response negative control asks about distinct positions as well.
                    location=(r.chrom,int(r.position0)+1,'+' if r.strand_code==0 else '-')
                    if location!=intended_by_guide[qr.guide_id]:
                        null_pairs.append((int(r.query),int(r.pam_class_code),names[0],int(r.mismatches)))
    genome_sites=pd.DataFrame(sites).sort_values(['query','pam_class','weighted_penalty','mismatches','chrom','site_start','strand'])
    genome_sites['intended']=[(r.chrom,r.site_start,r.strand)==intended[r.query] for r in genome_sites.itertuples()]
    assert genome_sites.loc[genome_sites.intended].groupby('query').size().eq(1).all()
    assert genome_sites.intended.sum()==64
    # Recover actual PAM letters from the raw genome for every retained real site.
    genome_sites['pam']=''
    for chrom,indices in genome_sites.groupby('chrom').groups.items():
        seq=read_2bit(GENOME,[chrom])[chrom]
        for i in indices:
            r=genome_sites.loc[i];p=int(r.site_start)-1
            bases=seq[p+20:p+23] if r.strand=='+' else COMPLEMENT[seq[p:p+3][::-1]]
            genome_sites.at[i,'pam']=''.join(LETTERS[bases])
        del seq
    genome_sites['spacer_pam']=genome_sites.protospacer+genome_sites.pam
    intended_rows=genome_sites.loc[genome_sites.intended].set_index('query').loc[range(64)]
    assert intended_rows.spacer_pam.tolist()==guides.hg38_spacer_pam.tolist()
    associations=pd.DataFrame(assoc).sort_values(['query','pam_class','weighted_penalty','annotation_gene','chrom','site_start'])
    associations['intended_physical']=[(r.chrom,r.site_start,r.strand)==intended[r.query] for r in associations.itertuples()]
    associations['is_target']=[r.annotation_gene in (guides.iloc[r.query].gene,'HSPB11' if guides.iloc[r.query].gene=='IFT25' else guides.iloc[r.query].gene)
                               or r.matrix_gene==guides.iloc[r.query].gene for r in associations.itertuples()]
    save(genome_sites,out,'genome_sites');save(associations,out,'promoter_sites')
    npairs=pd.DataFrame(null_pairs,columns=['query','pam_class_code','matrix_gene','mismatches'])
    if len(npairs): npairs=npairs.groupby(['query','pam_class_code','matrix_gene'],as_index=False).mismatches.min()
    save(npairs,out,'scrambled_promoter_pairs')
    return guides,queries,genome_sites,associations,npairs


def build_counts(scan,out,guides,queries,sites):
    counts=np.load(scan/'counts.npy');counts_off=counts.copy()
    for r in sites.loc[sites.intended].itertuples():
        pam=PAMS.index(r.pam_class)
        counts_off[r.query,pam,r.mismatches,0]-=1
        counts_off[r.query,pam,r.mismatches,1]-=int(r.promoter_union)
    rows=[]
    for q in queries.itertuples():
        for pi,pam in enumerate(PAMS):
            for si,scope in enumerate(('genome','promoter')):
                row=dict(query=q.query,guide_id=q.guide_id,kind=q.kind,draw=q.draw,pam_class=pam,scope=scope)
                row.update({f'mm_{m}':int(counts_off[q.query,pi,m,si]) for m in range(5)})
                row['count']=sum(row[f'mm_{m}'] for m in range(5))
                row['intended_removed']=int(counts[q.query,pi,:,si].sum()-counts_off[q.query,pi,:,si].sum())
                rows.append(row)
    frame=save(pd.DataFrame(rows),out,'query_counts')
    null=[]
    for (gid,kind,pam,scope),f in frame.loc[frame.kind!='real'].groupby(['guide_id','kind','pam_class','scope']):
        real=frame.loc[(frame.guide_id==gid)&(frame.kind=='real')&(frame.pam_class==pam)&(frame.scope==scope)].iloc[0]
        values=f['count'].to_numpy();obs=int(real['count']);k=int((values>=obs).sum());n=len(values)
        original=guides.loc[guides.guide_id==gid,'spacer'].iloc[0]
        qs=queries.loc[(queries.guide_id==gid)&(queries.kind==kind),'spacer']
        null.append(dict(guide_id=gid,kind=kind,pam_class=pam,scope=scope,observed=obs,
                         null_mean=float(values.mean()),null_median=float(np.median(values)),
                         null_low=float(np.quantile(values,.025)),null_high=float(np.quantile(values,.975)),
                         excess=obs-float(values.mean()),log2_excess=float(np.log2((obs+1)/(values.mean()+1))),
                         empirical_tail=(k+1)/(n+1),null_ge_observed=k,draws=n,
                         tail_mc_low=stats.beta.ppf(.025,k,n-k+1) if k else 0,
                         tail_mc_high=stats.beta.ppf(.975,k+1,n-k) if k<n else 1,
                         unique_spacers=qs.nunique(),identity_draws=int((qs==original).sum())))
    null=save(pd.DataFrame(null),out,'composition_null')
    features=[sequence_features(s) for s in guides.spacer]
    atlas=guides[['gene','guide','guide_id','spacer','pam','hg38_spacer_pam','chrom','spacer_start','spacer_end',
                  'pam_start','pam_end','strand','Orientation','offset','on_target','kd','kd_low','kd_high','cells']].copy()
    for col in features[0]: atlas[col]=[f[col] for f in features]
    primary={f'chr{i}' for i in range(1,23)}|{'chrX','chrY','chrM'}
    for pam in PAMS:
        primary_counts=sites.loc[~sites.intended & sites.chrom.isin(primary) & (sites.pam_class==pam)].groupby('guide_id').size()
        atlas[f'primary_genome_{pam}_offtarget']=atlas.guide_id.map(primary_counts).fillna(0).astype(int)
    for pam in PAMS:
        for scope in ('genome','promoter'):
            f=frame.loc[(frame.kind=='real')&(frame.pam_class==pam)&(frame.scope==scope)].set_index('guide_id')
            atlas[f'{scope}_{pam}_offtarget']=atlas.guide_id.map(f['count'])
            for m in range(5): atlas[f'{scope}_{pam}_mm{m}']=atlas.guide_id.map(f[f'mm_{m}'])
            for kind in ('mono','dinuc'):
                f=null.loc[(null.kind==kind)&(null.pam_class==pam)&(null.scope==scope)].set_index('guide_id')
                atlas[f'{scope}_{pam}_{kind}_excess']=atlas.guide_id.map(f.excess)
                atlas[f'{scope}_{pam}_{kind}_log2_excess']=atlas.guide_id.map(f.log2_excess)
    save(atlas,out,'atlas_64_guides')
    # All per-position profiles, including zeros, separately for each PAM/scope/mismatch count.
    profiles=[]
    for gid in atlas.guide_id:
        s=sites.loc[(sites.guide_id==gid)&~sites.intended]
        for pam in PAMS:
            for scope in ('genome','promoter'):
                f=s.loc[(s.pam_class==pam)&((s.promoter_union) if scope=='promoter' else True)]
                for mm in range(1,5):
                    g=f.loc[f.mismatches==mm]; hist=Counter(int(p) for text in g.mismatch_positions for p in str(text).split(';') if p)
                    for pos in range(1,21): profiles.append(dict(guide_id=gid,pam_class=pam,scope=scope,mismatches=mm,
                                            position=pos,sites=len(g),mismatched_sites=hist[pos],fraction=hist[pos]/len(g) if len(g) else np.nan))
    save(pd.DataFrame(profiles),out,'mismatch_profiles')
    correlations=[]
    for pam in PAMS:
        for scope in ('genome','promoter'):
            for feature in ('gc','seed_gc','cpg'):
                for outcome in (f'{scope}_{pam}_offtarget',f'{scope}_{pam}_dinuc_log2_excess'):
                    for within in (False,True):
                        correlations.append(dict(pam_class=pam,scope=scope,**bootstrap_correlation(atlas,feature,outcome,within)))
    save(pd.DataFrame(correlations),out,'correlations')
    return atlas,frame,null


def response_analysis(out,guides,queries,sites,associations,npairs,universe,distinct_only=False,negative_reference=None):
    domains,events=prepare_response(universe,guides)
    gene_groups=sorted(guides.gene.unique());cluster={r.guide_id:gene_groups.index(r.gene) for r in guides.itertuples()}
    mapped=associations.loc[associations.matrix_gene.fillna('')!=''].copy()
    mapped=mapped.loc[~mapped.is_target]
    if distinct_only:mapped=mapped.loc[~mapped.intended_physical]
    best=mapped.groupby(['guide_id','pam_class','matrix_gene'],as_index=False).agg(
        mismatches=('mismatches','min'),score=('position_score','max'),abs_distance=('abs_distance','min'))
    lookup={(g,p):f.set_index('matrix_gene') for (g,p),f in best.groupby(['guide_id','pam_class'])}
    classes=['0-2','3','4','none<=4']; measures=['response_down','response_up','private_z5_down','private_bh_down','private_z4_down']
    enrichment=[];coverage=[];pairrows=[];distance=[]
    for measure in measures:
        for pam in PAMS:
            nums=np.zeros((4,16));dens=np.zeros((4,16)); dn=np.zeros((4,16));dd=np.zeros((4,16))
            for r in guides.itertuples():
                domain=domains[measure,r.guide_id];moved=events[measure,r.guide_id];c=cluster[r.guide_id]
                f=lookup.get((r.guide_id,pam),pd.DataFrame(columns=['mismatches','score','abs_distance']))
                bins={}
                for gene in domain:
                    mm=int(f.loc[gene,'mismatches']) if gene in f.index else 99
                    bins[gene]=0 if mm<=2 else 1 if mm==3 else 2 if mm==4 else 3
                    b=bins[gene];dens[b,c]+=1;nums[b,c]+=gene in moved
                    dist=float(f.loc[gene,'abs_distance']) if gene in f.index else np.nan
                    db=0 if dist<=100 else 1 if dist<=500 else 2 if dist<=1000 else 3
                    dd[db,c]+=1;dn[db,c]+=gene in moved
                    if measure in ('response_down','response_up') and gene in moved:
                        pairrows.append(dict(guide_id=r.guide_id,target=r.gene,gene=gene,measure=measure,pam_class=pam,
                                             site_class=classes[b],mismatches=mm if mm<99 else np.nan,abs_distance=dist))
                withsite=sum(bins[g]!=3 for g in moved)
                coverage.append(dict(guide_id=r.guide_id,target=r.gene,guide=r.guide,pam_class=pam,measure=measure,
                                     tested=len(domain),moved=len(moved),with_site=withsite,no_site=len(moved)-withsite,
                                     no_site_fraction=(len(moved)-withsite)/len(moved) if moved else np.nan))
            for b,label in enumerate(classes): enrichment.append(dict(measure=measure,pam_class=pam,site_class=label,**ci_rate(nums[b],dens[b])))
            for b,label in enumerate(('<=100','101-500','501-1000','no site')):
                distance.append(dict(measure=measure,pam_class=pam,distance_class=label,**ci_rate(dn[b],dd[b])))
    suffix='_distinct_sites' if distinct_only else ''
    enrich=save(pd.DataFrame(enrichment),out,'response_enrichment'+suffix);cover=save(pd.DataFrame(coverage),out,'response_coverage'+suffix)
    save(pd.DataFrame(pairrows).sort_values(['guide_id','measure','pam_class','gene']),out,'moved_gene_sites'+suffix)
    save(pd.DataFrame(distance),out,'tss_distance_enrichment'+suffix)
    if distinct_only:return enrich,cover
    # Exact old-window reproduction: same v32-to-matrix mapping, same private universe.
    old=pd.read_csv(ROOT/'results/runs/20260927T202534Z_notebook01_5/promoter_sites_le3mm.csv')
    mapping=pd.read_csv(out/'annotation_mapping.csv').fillna('');ml=mapping.set_index('annotation_gene').matrix_gene.to_dict()
    old['matrix_gene']=old.gene.map(ml).fillna('')
    old=old.groupby(['Guide','matrix_gene']).mismatches.min()
    check=[]
    for b,label in enumerate(('0-2','3','none<=3')):
        n=d=0
        for r in guides.itertuples():
            domain=domains['private_z4_down',r.guide_id];moved=events['private_z4_down',r.guide_id]
            for g in domain:
                mm=int(old.get((r.guide_id,g),99));klass=0 if mm<=2 else 1 if mm==3 else 2
                if klass==b: d+=1;n+=g in moved
        check.append(dict(site_class=label,events=n,pairs=d,rate=n/d))
    check=save(pd.DataFrame(check),out,'old_scan_bridge')
    prior=pd.read_csv(PRIVATE/'private_site_enrichment_rank_sum.csv')
    assert check.events.tolist()==[6,7,522],check
    assert check.pairs.tolist()==[30,141,537241],check
    # Scrambled spacers: carry every draw through the SAME gene universe, response and mismatch bins.
    null_events=[]
    for (qid,pamcode),f in npairs.groupby(['query','pam_class_code'],sort=True):
        q=queries.iloc[int(qid)];gid=q.guide_id;pam=PAMS[int(pamcode)]
        target=guides.loc[guides.guide_id==gid,'gene'].iloc[0]
        f=f.loc[f.matrix_gene!=target].set_index('matrix_gene')
        for measure in ('response_down','response_up','private_z5_down'):
            domain=domains[measure,gid];moved=events[measure,gid]
            for b,label in enumerate(classes[:-1]):
                genes=set(f.index[(f.mismatches<=2) if b==0 else (f.mismatches==b+2)]) & domain
                null_events.append(dict(query=int(qid),guide_id=gid,target=target,kind=q.kind,draw=q.draw,pam_class=pam,
                                        measure=measure,site_class=label,pairs=len(genes),events=len(genes&moved)))
    ne=pd.DataFrame(null_events);save(ne,out,'scrambled_response_per_query')
    # Include zero-site draws explicitly, then compare panel rates with Monte Carlo distributions across draws.
    negative=[]
    for kind in ('mono','dinuc'):
        for pam in PAMS:
            for measure in ('response_down','response_up','private_z5_down'):
                for label in classes[:-1]:
                    f=ne.loc[(ne.kind==kind)&(ne.pam_class==pam)&(ne.measure==measure)&(ne.site_class==label)]
                    agg=f.groupby('draw')[['pairs','events']].sum().reindex(range(64),fill_value=0)
                    rates=(agg.events/agg.pairs.replace(0,np.nan)).dropna()
                    reference=enrich if negative_reference is None else negative_reference
                    real=reference.loc[(reference.pam_class==pam)&(reference.measure==measure)&(reference.site_class==label)].iloc[0]
                    k=int((rates>=real.rate).sum());n=len(rates)
                    # Conditional gene-cluster bootstrap over mean null counts, separate from shuffle MC variation.
                    cf=f.groupby('target')[['events','pairs']].sum().reindex(gene_groups,fill_value=0)/64
                    interval=ci_rate(cf.events,cf.pairs)
                    negative.append(dict(kind=kind,pam_class=pam,measure=measure,site_class=label,
                        mean_pairs=float(agg.pairs.mean()),mean_events=float(agg.events.mean()),
                        null_rate=interval['rate'],cluster_low=interval['low'],cluster_high=interval['high'],
                        shuffle_rate_low=float(rates.quantile(.025)) if n else np.nan,
                        shuffle_rate_high=float(rates.quantile(.975)) if n else np.nan,
                        observed_rate=real.rate,empirical_tail=(k+1)/(n+1),valid_draws=n))
    save(pd.DataFrame(negative),out,'scrambled_response_summary')
    # Explicitly union PAM evidence only for a yes/no response-coverage question; never sum PAM site counts.
    union=[]
    for measure in measures:
        for r in guides.itertuples():
            moved=events[measure,r.guide_id]
            found=set(best.loc[best.guide_id==r.guide_id,'matrix_gene'])
            union.append(dict(guide_id=r.guide_id,target=r.gene,guide=r.guide,measure=measure,moved=len(moved),
                              with_either_pam_site=len(moved&found),no_either_pam_site=len(moved-found)))
    save(pd.DataFrame(union),out,'response_coverage_either_pam')
    return enrich,cover


def figures(out):
    atlas=pd.read_csv(out/'atlas_64_guides.csv');null=pd.read_csv(out/'composition_null.csv')
    enrich=pd.read_csv(out/'response_enrichment.csv');coverage=pd.read_csv(out/'response_coverage_either_pam.csv')
    plt.rcParams.update({'font.size':9,'figure.dpi':120,'savefig.dpi':120})
    fig,axs=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for pi,pam in enumerate(PAMS):
        for si,scope in enumerate(('genome','promoter')):
            ax=axs[si,pi];c=f'{scope}_{pam}_offtarget'
            ax.scatter(atlas.gc,atlas[c],s=19,alpha=.65)
            r=atlas.loc[(atlas.gene=='COTL1')&(atlas.guide=='g2')].iloc[0]
            ax.scatter([r.gc],[r[c]],c='crimson',s=65);ax.annotate('COTL1 g2',(r.gc,r[c]),xytext=(-5,5),ha='right',textcoords='offset points')
            ax.set(yscale='symlog',xlabel='Spacer GC fraction',ylabel='Other physical sites (<=4 mismatches)',title=f'{scope}: {pam}')
    fig.savefig(out/'gc_and_sites.png');plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(11,8),layout='constrained')
    order=atlas.guide_id.tolist();x=np.arange(len(order))
    for pi,pam in enumerate(PAMS):
        for si,scope in enumerate(('genome','promoter')):
            ax=axs[si,pi]; f=null.loc[(null.kind=='dinuc')&(null.pam_class==pam)&(null.scope==scope)].set_index('guide_id').loc[order]
            ax.vlines(x,f.null_low,f.null_high,color='#aaa',lw=1);ax.scatter(x,f.null_median,s=9,c='#555',label='dinucleotide null median / 95% range')
            ax.scatter(x,f.observed,s=14,c=['crimson' if ('COTL1_CGGCGGGGATGGGAGCGCGG'==g) else 'tab:blue' for g in order],label='observed, intended site removed')
            ax.set(yscale='symlog',title=f'{scope}: {pam}',ylabel='Physical sites',xticks=np.arange(1.5,64,4),xticklabels=atlas.gene.drop_duplicates())
            ax.tick_params(axis='x',rotation=90);ax.legend(fontsize=6)
    fig.savefig(out/'composition_adjusted.png');plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    fig.suptitle('All promoter associations; shared intended positions included',fontsize=10)
    for pi,pam in enumerate(PAMS):
        ax=axs[pi]
        for k,measure in enumerate(('response_down','response_up','private_z5_down')):
            f=enrich.loc[(enrich.pam_class==pam)&(enrich.measure==measure)].set_index('site_class').loc[['0-2','3','4','none<=4']]
            x=np.arange(4)+(k-1)*.15
            ax.errorbar(x,f.rate,yerr=[np.maximum(0,f.rate-f.low),np.maximum(0,f.high-f.rate)],fmt='o',ms=4,capsize=2,label=measure)
        ax.set_yscale('symlog',linthresh=.001)
        ax.set(xticks=range(4),xticklabels=['0-2','3','4','none <=4'],title=pam,
               xlabel='Best promoter-site mismatch class',ylabel='Fraction of tested guide x gene pairs')
        ax.legend(fontsize=7)
    fig.savefig(out/'response_enrichment.png');plt.close(fig)
    profile=pd.read_csv(out/'mismatch_profiles.csv');f=profile.loc[(profile.guide_id=='COTL1_CGGCGGGGATGGGAGCGCGG')&(profile.scope=='promoter')]
    fig,axs=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
    for pam in PAMS:
        p=f.loc[f.pam_class==pam].groupby('position')[['mismatched_sites','sites']].sum()
        axs[0].plot(p.index,p.mismatched_sites/p.sites,marker='.',label=pam)
    axs[0].axvspan(8.5,20.5,alpha=.12,color='red');axs[0].set(xlabel='Spacer position (20 next to PAM)',ylabel='Fraction mismatched',title='COTL1 g2 promoter candidates');axs[0].legend()
    p=coverage.loc[coverage.measure=='response_down'].set_index('guide_id').loc[order]
    axs[1].bar(x:=np.arange(64),p.no_either_pam_site,label='No site in either searched PAM class',color='#aaa')
    axs[1].bar(x,p.with_either_pam_site,bottom=p.no_either_pam_site,label='At least one promoter site',color='tab:blue')
    axs[1].set(xticks=np.arange(1.5,64,4),xticklabels=atlas.gene.drop_duplicates(),ylabel='BH-ranked decreases',title='How much remains without a site?')
    axs[1].tick_params(axis='x',rotation=90);axs[1].legend(fontsize=6)
    fig.savefig(out/'seed_and_unexplained.png');plt.close(fig)


def build_tables(scan,out):
    out.mkdir(parents=True,exist_ok=True)
    for name in ['queries.csv','input_verification.csv','gene_universe.csv','annotation_mapping.csv','scan_coverage.csv']:
        shutil.copyfile(scan/name,out/name)
    guides,queries,sites,assoc,npairs=annotate(scan,out)
    atlas,counts,null=build_counts(scan,out,guides,queries,sites)
    universe=pd.read_csv(scan/'gene_universe.csv')
    strict,_=response_analysis(out,guides,queries,sites,assoc,npairs,universe,distinct_only=True)
    response_analysis(out,guides,queries,sites,assoc,npairs,universe,negative_reference=strict)
    # Rank all per-guide sites, without truncating the underlying complete tables.
    save(sites.loc[~sites.intended].groupby(['guide_id','pam_class'],sort=False).head(10),out,'top_genome_sites_per_guide')
    save(assoc.loc[~assoc.is_target & ~assoc.intended_physical].groupby(['guide_id','pam_class'],sort=False).head(10),out,'top_promoter_sites_per_guide')
    scanmeta=json.loads((scan/'manifest.json').read_text())
    metrics=pd.DataFrame([dict(metric='guides',value=len(atlas)),dict(metric='target_genes',value=atlas.gene.nunique()),
        dict(metric='genome_contigs',value=len(pd.read_csv(scan/'scan_coverage.csv'))),
        dict(metric='scan_peak_rss_mib',value=scanmeta['peak_rss_mib']),dict(metric='scan_seconds',value=scanmeta['elapsed_seconds']),
        dict(metric='scan_pam_positions',value=pd.read_csv(scan/'scan_coverage.csv').pam_positions.sum()),
        dict(metric='genome_real_sites_including_intended',value=len(sites)),dict(metric='promoter_gene_site_associations',value=len(assoc)),
        dict(metric='analysis_peak_rss_mib',value=0)])
    # Resource use belongs in the manifest; deterministic table records only scan's measured resource values.
    metrics=metrics.loc[metrics.metric!='analysis_peak_rss_mib'];save(metrics,out,'facts')
    figures(out)
