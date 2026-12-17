"""Audit the recorded move and notebook setup without rerunning experiments."""
from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import nbformat
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from ogfg.manifest import git_info, sha256_file
from ogfg.layout import verify_inputs


def main():
    job = os.environ.get('SLURM_JOB_ID')
    if not job or 'JobState=RUNNING' not in subprocess.check_output(['scontrol','show','job','-o',job],text=True):
        raise RuntimeError('Run inside a valid Slurm allocation.')
    started = datetime.now(timezone.utc)
    run_id = started.strftime('%Y%m%dT%H%M%SZ') + '_layout_v1'
    out = ROOT/'results/runs'/run_id
    out.mkdir(parents=True,exist_ok=False)
    input_names = ['docs/layout_inventory_v1.json','docs/layout_migration_v1.json',
                   'docs/decisions/011-project-layout.md','src/ogfg/layout.py','scripts/16_verify_layout.py']
    inputs = {p:sha256_file(ROOT/p) for p in input_names}
    record = dict(run_id=run_id,status='running',analysis='layout_integrity',git=git_info(),
        command=[sys.executable,*sys.argv],project_root=str(ROOT),slurm_job_id=job,node=socket.gethostname(),
        started_utc=started.isoformat(),inputs=inputs,outputs={})
    def save(): (out/'manifest.json').write_text(json.dumps(record,indent=2)+'\n')
    save()
    try:
        inventory = json.loads((ROOT/'docs/layout_inventory_v1.json').read_text())
        ledger = json.loads((ROOT/'docs/layout_migration_v1.json').read_text())
        working_docs = {'CLAUDE.md','docs/research_workflow.md','agent/STATUS.md','docs/labnotebook/2026-09-09.md',
                        'reports/notebook_review_2026-09-09.md','results/RUNS.md'}
        rows=[]
        for before in inventory['files']:
            path = ROOT.parent/before['new']
            relative = str(path.relative_to(ROOT))
            if before['link'] is not None:
                assert path.is_symlink() and os.readlink(path)==before['link']
                current=None; kind='preserved_symlink'
            else:
                current=sha256_file(path)
                kind='content_preserved'
                if current != before['sha256']:
                    if relative in working_docs:
                        kind='working_document_update'
                    else:
                        transition=ledger['runner_transitions'].get(relative)
                        assert transition and transition['before_sha256']==before['sha256'] and transition['after_sha256']==current,relative
                        kind='runner_path_adaptation'
            rows.append(dict(old_path=before['old'],new_path=before['new'],before_sha256=before['sha256'],after_sha256=current,status=kind))
        for name,target in inventory['links'].items():
            assert (ROOT/name).is_symlink() and os.readlink(ROOT/name)==target and (ROOT/name).exists()
        table=pd.DataFrame(rows)
        table.to_csv(out/'file_checks.csv',index=False)
        # Verify latest preserved analysis inputs, including explicit historical runner transitions.
        analysis = json.loads((ROOT/'results/runs/20260909T151137Z_guide_transfer_v1/manifest.json').read_text())
        current, transitions=verify_inputs(ROOT,{**analysis['inputs_after'],**analysis['outputs']})
        # All notebooks must discover the new project root; only execute their first setup cell.
        os.chdir(ROOT)
        setups=[]
        for path in sorted((ROOT/'notebooks').glob('*.ipynb')):
            nb=nbformat.read(path,4); nbformat.validate(nb)
            cell=next(c for c in nb.cells if c.cell_type=='code')
            assert '.mkdir(' not in cell.source, 'Setup unexpectedly writes a directory'
            namespace={'display':lambda *args,**kwargs:None}
            with redirect_stdout(StringIO()):
                exec(compile(cell.source,str(path)+' setup','exec'),namespace)
            assert namespace['ROOT']==ROOT,path
            committed=subprocess.check_output(['git','show','HEAD:./notebooks/'+path.name],cwd=ROOT)
            assert committed==path.read_bytes(),path
            setups.append(dict(notebook=path.name,root=str(namespace['ROOT']),sha256=sha256_file(path),setup='passed'))
        pd.DataFrame(setups).to_csv(out/'notebook_setup_checks.csv',index=False)
        for p,h in {**inputs,**current}.items():assert sha256_file(ROOT/p)==h,p
        for name in ['file_checks.csv','notebook_setup_checks.csv']:
            p=out/name;h=sha256_file(p);record['outputs'][str(p.relative_to(ROOT))]=h
            p.with_name(p.name+'.sha256').write_text(h+'  '+p.name+'\n')
        record.update(status='completed',finished_utc=datetime.now(timezone.utc).isoformat(),
            file_counts=table.status.value_counts().to_dict(),notebooks_checked=len(setups),
            lustre_links=len(inventory['links']),historical_runner_transitions=transitions,
            preserved_analysis_inputs_and_outputs=current)
        save()
        (out/'manifest.json.sha256').write_text(sha256_file(out/'manifest.json')+'  manifest.json\n')
        with (ROOT/'results/RUNS.md').open('a') as f:
            f.write(f'- [{run_id}](runs/{run_id}/manifest.json): folder relocation audit; all eight notebook setups, file preservation and Lustre links checked.\n')
        print('COMPLETED',out,record['file_counts'])
    except BaseException as error:
        record.update(status='failed',finished_utc=datetime.now(timezone.utc).isoformat(),error=str(error));save();raise


if __name__=='__main__':main()
