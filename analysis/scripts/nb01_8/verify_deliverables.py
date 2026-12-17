"""Independent final file, notebook, coordinate, count and legacy-site checks."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import shutil
import hashlib
import tarfile
import nbformat
import numpy as np
import pandas as pd
from ogfg.offtarget_atlas import sha256
from ogfg.sequence_scan import read_2bit,COMPLEMENT,LETTERS
ROOT=Path(__file__).resolve().parents[2]


def main(runid):
    out=ROOT/'results/runs'/runid;m=json.loads((out/'manifest.json').read_text())
    hashes=0;archived_revisions=[]
    assert sha256(out/'source_files.tar.gz')==m['outputs']['source_files.tar.gz']
    for group in ['inputs','artefacts']:
        for name,digest in m[group].items():
            if sha256(ROOT/name)!=digest:
                # Notebook-stage sources are immutable snapshots even when a later,
                # separately pinned report/audit stage improves its own unused script.
                assert group=='inputs' and name in {
                    'scripts/nb01_8/write_report.py','scripts/nb01_8/verify_deliverables.py'},(group,name)
                with tarfile.open(out/'source_files.tar.gz') as archive:
                    assert hashlib.sha256(archive.extractfile(name).read()).hexdigest()==digest,name
                archived_revisions.append(name)
            hashes+=1
    for name,digest in m['outputs'].items():
        assert sha256(out/name)==digest,name
        assert (out/(name+'.sha256')).read_text().split()[0]==digest,name
        hashes+=1
    report=(ROOT/'docs/consultations/020-guide-offtarget-atlas.report.md').read_text()
    numbers=pd.read_csv(out/'report_numbers.csv',dtype=str)
    for r in numbers.itertuples():
        frame=pd.read_csv(out/r.table)
        for key,value in json.loads(r.selector).items():frame=frame.loc[frame[key]==value]
        assert len(frame)==1
        assert np.isclose(float(frame.iloc[0][r.column]),float(r.value),rtol=1e-12,atol=0)
        assert r.formatted in report
    testlog=ROOT/'logs/notebook01_8_pytest.log'
    assert '187 passed' in testlog.read_text()
    shutil.copyfile(testlog,out/'pytest.log')
    m['outputs']['pytest.log']=sha256(out/'pytest.log')
    (out/'pytest.log.sha256').write_text(sha256(out/'pytest.log')+'  pytest.log\n')
    a=pd.read_csv(out/'atlas_64_guides.csv');sites=pd.read_csv(out/'genome_sites.csv')
    assert len(a)==64 and a.gene.nunique()==16 and a.groupby('gene').size().eq(4).all()
    assert not sites.duplicated(['guide_id','chrom','site_start','strand']).any()
    ref={r.guide_id:r.spacer for r in a.itertuples()}
    for r in sites.itertuples():
        mm=[i+1 for i,(x,y) in enumerate(zip(ref[r.guide_id],r.protospacer)) if x!=y]
        stored=[] if pd.isna(r.mismatch_positions) else [int(float(v)) for v in str(r.mismatch_positions).split(';')]
        assert len(mm)==r.mismatches<=4 and mm==stored
        assert r.pam[1:] in ('GG','AG') and r.spacer_pam==r.protospacer+r.pam
    for chrom,group in sites.groupby('chrom'):
        seq=read_2bit(ROOT/'data/raw/genome_hg38/hg38.2bit',[chrom])[chrom]
        for r in group.itertuples():
            bases=seq[r.site_start-1:r.site_end]
            if r.strand=='-':bases=COMPLEMENT[bases[::-1]]
            assert ''.join(LETTERS[bases])==r.spacer_pam,(r.guide_id,r.chrom,r.site_start)
        del seq
    old=pd.read_csv(ROOT/'results/runs/20260927T202534Z_notebook01_5/promoter_sites_le3mm.csv')
    keys=lambda f,idcol:set(zip(f[idcol],f.chrom,f.site_start,f.strand,f.mismatches,f.protospacer))
    missing=keys(old,'Guide')-keys(sites,'guide_id')
    unexpected=[row for row in missing if set(row[-1])-set('ACGT')==set()]
    assert not unexpected,('Unambiguous old sites absent from wider genome scan',unexpected)
    ambiguous=pd.DataFrame(sorted(missing),columns=['guide_id','chrom','site_start','strand','mismatches','protospacer'])
    ambiguous['reason']='reference contains an unresolved base; excluded by unambiguous-23mer rule'
    ambiguous.to_csv(out/'legacy_excluded_ambiguous.csv',index=False)
    assoc=pd.read_csv(out/'promoter_sites.csv')
    shared=assoc.loc[assoc.intended_physical & ~assoc.is_target]
    shared.to_csv(out/'shared_intended_promoters.csv',index=False)
    strict=pd.read_csv(out/'response_enrichment_distinct_sites.csv')
    allsites=pd.read_csv(out/'response_enrichment.csv')
    for col in ['pairs','events']:
        assert strict.groupby(['measure','pam_class'])[col].sum().equals(allsites.groupby(['measure','pam_class'])[col].sum())
    for name in ['legacy_excluded_ambiguous.csv','shared_intended_promoters.csv']:
        m['outputs'][name]=sha256(out/name)
        (out/(name+'.sha256')).write_text(sha256(out/name)+'  '+name+'\n')
    off=sites.loc[~sites.intended]
    for r in a.itertuples():
        for pam in ('NGG','NAG'):
            f=off.loc[(off.guide_id==r.guide_id)&(off.pam_class==pam)]
            assert getattr(r,'genome_'+pam+'_offtarget')==len(f)
            assert getattr(r,'promoter_'+pam+'_offtarget')==f.promoter_union.sum()
    notebooks=[]
    for rel in ['notebooks/01_8_guide_offtarget_atlas.ipynb','notebooks/eng/01_8_guide_offtarget_atlas.ipynb']:
        nb=nbformat.read(ROOT/rel,as_version=4);nbformat.validate(nb)
        codes=[c for c in nb.cells if c.cell_type=='code']
        assert [c.execution_count for c in codes]==list(range(1,len(codes)+1))
        assert not [o for c in codes for o in c.outputs if o.output_type=='error' or o.get('name')=='stderr']
        headings='\n'.join(c.source for c in nb.cells if c.cell_type=='markdown')
        if '/eng/' in rel:assert not re.search('[Ѐ-ӿ]',headings)
        atlas_output=next(c for c in codes if c.source.startswith('atlas = table'))
        html=''.join(o.get('data',{}).get('text/html','') for o in atlas_output.outputs)
        assert all(sp in html for sp in a.spacer)
        assert all(sp in html for sp in a.hg38_spacer_pam)
        assert (ROOT/rel).stat().st_size < 5_000_000
        assert (ROOT/rel).with_suffix('.html').stat().st_size < 5_000_000
        notebooks.append(dict(path=rel,cells=len(nb.cells),executed_code_cells=len(codes),all_sequences_displayed=True))
    result=dict(run_id=runid,checked_hash_entries=hashes,atlas_rows=len(a),real_sites=len(sites),
                checked_report_numeric_selectors=len(numbers),
                legacy_physical_sites=len(keys(old,'Guide')),legacy_unambiguous_sites_missing=0,
                legacy_ambiguous_sites_excluded=len(ambiguous),shared_intended_promoter_associations=len(shared),
                archived_input_revisions=archived_revisions,distinct_site_pair_and_event_totals_preserved=True,
                all_real_site_sequences_rechecked=True,notebooks=notebooks,
                english_byte_match=m['english_byte_match'],english_check_files=m['english_check_files'],
                pytest='187 passed; other independent version test_guide_sequence.py excluded without importing it',
                scan_peak_rss_mib=m['scan_peak_rss_mib'],git_commit_available=False,
                git_limitation='Original .git/index.lock creation rejected: read-only file system',
                script_sha256=sha256(__file__))
    path=out/'validation.json';path.write_text(json.dumps(result,indent=2)+'\n')
    path.with_name(path.name+'.sha256').write_text(sha256(path)+'  '+path.name+'\n')
    m['outputs'][path.name]=sha256(path)
    m['validation_source']={str(Path(__file__).relative_to(ROOT)):sha256(__file__)}
    m['output_lustre_path']=str(out.resolve())
    (out/'manifest.json').write_text(json.dumps(m,indent=2,ensure_ascii=False)+'\n')
    (out/'manifest.json.sha256').write_text(sha256(out/'manifest.json')+'  manifest.json\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run_id');main(parser.parse_args().run_id)
