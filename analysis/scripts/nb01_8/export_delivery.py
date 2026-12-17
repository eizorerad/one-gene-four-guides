"""Export own additive changes when the original Git directory is read-only.

This never writes to Git or captures another version's code. Shared-file patches
contain only our bounded additions, preserving concurrent edits in the owner version.
"""
from datetime import datetime,timezone
import difflib
import json
import re
from pathlib import Path
import subprocess
import tarfile
from ogfg.offtarget_atlas import sha256
ROOT=Path(__file__).resolve().parents[2]
CACHE=ROOT/'cache/notebook01_8'


def main():
    delivery=CACHE/'delivery';delivery.mkdir(exist_ok=True)
    sources=[ROOT/'src/ogfg/offtarget_atlas.py',ROOT/'src/ogfg/offtarget_atlas_scan.cpp',ROOT/'tests/test_offtarget_atlas.py',
             ROOT/'scripts/71_run_notebook01_8.py',ROOT/'docs/decisions/033-guide-offtarget-atlas.md']
    sources += sorted(p for p in (ROOT/'scripts/nb01_8').iterdir() if p.is_file() and p.suffix in ('.py','.md','.json'))
    slug='020-guide-offtarget-atlas'
    suffixes=['plan.question.md','plan.answer.md','plan.stderr.txt','report.md','report.md.sha256',
              'review.question.md','review.answer.md','review.stderr.txt','review.md']
    sources += [ROOT/'docs/consultations'/(slug+'.'+s) for s in suffixes]
    renders=[]
    for directory in ['notebooks','notebooks/eng']:
        for ending in ['.ipynb','.html','.ipynb.sha256','.html.sha256']:
            renders.append(ROOT/directory/('01_8_guide_offtarget_atlas'+ending))
    baseline=CACHE/'shared_baseline'
    shared=[('agent/STATUS.md','STATUS.md'),('results/RUNS.md','RUNS.md'),('notebooks/README.md','README_ru.md'),
            ('notebooks/eng/README.md','README_en.md'),('docs/labnotebook/2026-10-21.md','lab_2026-10-21.md')]
    prefix_audit={};shared_patch=[]
    boundaries={
        'agent/STATUS.md':[
          ('## Independent atlas 01.8 — in progress','только для чтения; исходные чужие изменения сохранены.'),
          ('## Atlas 01.8 — analysis and delivery complete','Чужая работа сохранена.')],
        'results/RUNS.md':[
          ('- [20261021T204144Z_notebook01_8]','CSV/PNG outputs.'),
          ('- [20261021T204823Z_notebook01_8]','CSV/PNG outputs.'),
          ('- Atlas delivery note:','No older project result was replaced.')],
        'notebooks/README.md':[
          ('### Независимый атлас off-target мест','../docs/consultations/020-guide-offtarget-atlas.report.md).')],
        'notebooks/eng/README.md':[
          ('### Independent off-target atlas','../../docs/consultations/020-guide-offtarget-atlas.report.md).')],
        'docs/labnotebook/2026-10-21.md':[
          ('## Independent atlas 01.8 — scan and implementation','both notebooks and compare every CSV/PNG byte, finish report and provenance.'),
          ('### Atlas execution diagnostics and corrections','existing notebook or prior run was cancelled or changed.'),
          ('## Atlas 01.8 — final delivery','the larger project is created. English/Russian STATUS and both README rows updated.'),
          ('### Atlas export — concurrent shared edits','No shared file was rewritten.')],
    }
    for name,before in shared:
        old=(baseline/before).read_text();new=(ROOT/name).read_text()
        owner_version=new
        removed=0
        for start,end in boundaries[name]:
            pattern=r'(?m)^'+re.escape(start)+r'.*?'+re.escape(end)+r'\n'
            matches=list(re.finditer(pattern,owner_version,flags=re.S))
            assert len(matches)==1,(name,start,len(matches))
            match=matches[0];removed+=match.end()-match.start()
            owner_version=owner_version[:match.start()]+owner_version[match.end():]
        prefix_audit[name]={'baseline_prefix_sha256':sha256(baseline/before),'prefix_preserved':new.startswith(old),
                            'other_changes_since_baseline':not new.startswith(old),
                            'own_block_characters':removed,'patch_excludes_other_edits':True}
        shared_patch.append(''.join(difflib.unified_diff(owner_version.splitlines(True),new.splitlines(True),n=0,
                              fromfile='a/course_project/'+name,tofile='b/course_project/'+name)))
    def patch(paths):
        output=[]
        for p in paths:
            assert p.stat().st_size < 5_000_000,p
            relative=str(p.relative_to(ROOT.parent))
            result=subprocess.run(['git','diff','--no-index','--binary','--','/dev/null',relative],cwd=ROOT.parent,capture_output=True)
            assert result.returncode in (0,1),result.stderr.decode()
            output.append(result.stdout)
        return b''.join(output)
    files={'01-atlas-source.patch':patch(sources),
           '02-atlas-rendered.patch':patch(renders),
           '03-atlas-shared-additions.patch':''.join(shared_patch).encode()}
    for name,content in files.items():
        p=delivery/name;p.write_bytes(content)
        p.with_name(p.name+'.sha256').write_text(sha256(p)+'  '+p.name+'\n')
        check=subprocess.run(['git','apply','--numstat',str(p)],cwd=ROOT.parent,capture_output=True,text=True)
        assert check.returncode==0,(name,check.stderr)
    with tarfile.open(delivery/'atlas-owned-files.tar.gz','w:gz') as archive:
        for p in sources+renders:archive.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
    inventory={str(p.relative_to(ROOT)):sha256(p) for p in sources+renders}
    record=dict(created_utc=datetime.now(timezone.utc).isoformat(),git_written=False,
                original_git_limitation='Read-only .git/index.lock; commits unavailable',
                patches={name:sha256(delivery/name) for name in files},
                owned_files=inventory,shared_prefix_audit=prefix_audit,
                archive_sha256=sha256(delivery/'atlas-owned-files.tar.gz'),
                note='Apply to the owner baseline before these additions; the files are already present in the current workspace. No other-version source or data included.')
    (delivery/'delivery.json').write_text(json.dumps(record,indent=2)+'\n')
    for name in ['delivery.json','atlas-owned-files.tar.gz']:
        (delivery/(name+'.sha256')).write_text(sha256(delivery/name)+'  '+name+'\n')
    print('Exported own changes:',len(inventory),'files; shared-file additions isolated:',len(shared))
    print(delivery)

if __name__=='__main__':main()
