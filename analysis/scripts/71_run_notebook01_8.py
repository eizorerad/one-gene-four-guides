"""Run the independent atlas in both languages; require identical CSV/PNG bytes.

Bulk runs live on Lustre and have additive links under results/runs. Use the ogfg
Python executable when micromamba's home-cache lock is not writable.
"""
from datetime import datetime,timezone
import code as _stdlib_code  # pin stdlib before notebook source directory exposes code.py
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import shutil
import socket
import subprocess
import sys
import time
import tarfile
import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter
from jupyter_client import AsyncKernelManager
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/nb01_8'))
import build
from scan import prepare,verify_inputs,CACHE,PARAMETERS
from ogfg.offtarget_atlas import sha256


class IPCKernelManager(AsyncKernelManager):
    """Local IPC transport also works where loopback TCP is restricted."""
    def __init__(self,**kwargs):
        kwargs.setdefault('transport','ipc')
        kwargs.setdefault('ip',str(CACHE/'jupyter-ipc'))
        super().__init__(**kwargs)


def source_hash(nb):
    import hashlib
    return hashlib.sha256(json.dumps([(c.cell_type,c.source) for c in nb.cells],ensure_ascii=False).encode()).hexdigest()


def execute(path,runid,language,scan):
    os.environ['OGFG_RUN_ID']=runid;os.environ['OGFG_ATLAS_SCAN']=str(scan);os.environ['OGFG_LANGUAGE']=language
    nb=nbformat.read(path,as_version=4);digest=source_hash(nb)
    executor=os.environ.get('OGFG_ATLAS_EXECUTOR','inprocess')
    if executor=='nbclient':
        NotebookClient(nb,timeout=7200,startup_timeout=30,kernel_name='python3',
                       resources={'metadata':{'path':str(ROOT)}}).execute()
    elif executor=='inprocess':
        # Genuine Jupyter execute_request messages and MIME outputs, without sockets.
        # This supported ipykernel backend is suitable for this restricted local environment.
        from ipykernel.inprocess import InProcessKernelManager
        from ipykernel.inprocess.ipkernel import InProcessInteractiveShell
        InProcessInteractiveShell.clear_instance()
        manager=InProcessKernelManager();manager.start_kernel(show_banner=False)
        client=manager.client();client.start_channels()
        try:
            for i,c in enumerate(nb.cells):
                if c.cell_type!='code':continue
                print(f'{language}: execute cell {i+1}/{len(nb.cells)}',flush=True)
                client.execute(c.source,store_history=True,allow_stdin=False,stop_on_error=True)
                reply=client.get_shell_msg(timeout=30)['content']
                c.execution_count=reply['execution_count'];c.outputs=[]
                for msg in client.iopub_channel.get_msgs():
                    if msg['msg_type'] in ('display_data','execute_result','stream','error'):
                        c.outputs.append(nbformat.v4.output_from_msg(msg))
                if reply['status']!='ok':
                    nbformat.write(nb,path)
                    raise RuntimeError(f'Cell failed: {reply}')
        finally:
            client.stop_channels();manager.shutdown_kernel()
            InProcessInteractiveShell.clear_instance()
    else:
        raise ValueError('OGFG_ATLAS_EXECUTOR must be inprocess or nbclient')
    for c in nb.cells:
        if c.cell_type!='code':continue
        assert c.execution_count is not None
        for o in c.get('outputs',[]):
            assert o.output_type!='error',o
            assert o.get('name')!='stderr',o.get('text')
    nbformat.validate(nb);nbformat.write(nb,path)
    html,_=HTMLExporter().from_notebook_node(nb);path.with_suffix('.html').write_text(html)
    return digest,len(nb.cells)


def main():
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Slurm allocation required')
    os.environ.setdefault('IPYTHONDIR',str(CACHE/'ipython'))
    os.environ.setdefault('PYDEVD_DISABLE_FILE_VALIDATION','1')
    started=datetime.now(timezone.utc);scan=prepare()
    checked,_=verify_inputs()
    sources=[*sorted((ROOT/'scripts/nb01_8').glob('*.py')),*sorted((ROOT/'scripts/nb01_8').glob('*.md')),
             ROOT/'scripts/nb01_8/strings_ru.json',Path(__file__).resolve(),
             ROOT/'src/ogfg/offtarget_atlas.py',ROOT/'src/ogfg/offtarget_atlas_scan.cpp',ROOT/'src/ogfg/sequence_scan.py',
             ROOT/'tests/test_offtarget_atlas.py',ROOT/'docs/decisions/033-guide-offtarget-atlas.md']
    checked.update({str(p.relative_to(ROOT)):sha256(p) for p in sources})
    status=subprocess.check_output(['git','status','--porcelain=v1','-uall'],cwd=ROOT,text=True)
    build.main()
    runid=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_notebook01_8'
    real=CACHE/'runs'/runid;real.mkdir(parents=True)
    out=ROOT/'results/runs'/runid;out.symlink_to(real.resolve(),target_is_directory=True)
    enid=runid+'_en_check';enreal=CACHE/'runs'/enid;enreal.mkdir()
    enout=ROOT/'results/runs'/enid;enout.symlink_to(enreal.resolve(),target_is_directory=True)
    ru=ROOT/'notebooks'/build.NAME;en=ROOT/'notebooks/eng'/build.NAME
    print('Execute Russian copy',runid,flush=True);rhash,rcells=execute(ru,runid,'ru',scan)
    print('Execute English copy',flush=True);ehash,ecells=execute(en,enid,'en',scan)
    names=sorted(p.name for p in out.iterdir());ennames=sorted(p.name for p in enout.iterdir())
    assert names==ennames,(names,ennames)
    for n in names:assert sha256(out/n)==sha256(enout/n),f'Language mismatch: {n}'
    print('Byte-identical outputs:',len(names),flush=True)
    enout.unlink();shutil.rmtree(enreal)
    for p in sources:assert checked[str(p.relative_to(ROOT))]==sha256(p),f'Source changed: {p}'
    repeat,_=verify_inputs()
    for p,d in repeat.items():assert checked[p]==d,f'Input changed: {p}'
    shutil.copyfile(scan/'manifest.json',out/'scan_manifest.json')
    shutil.copyfile(ROOT/'logs/notebook01_8_scan.log',out/'scan.log')
    source_record={str(p.relative_to(ROOT)):sha256(p) for p in sources}
    (out/'source_hashes.json').write_text(json.dumps(source_record,indent=2)+'\n')
    with tarfile.open(out/'source_files.tar.gz','w:gz') as archive:
        for p in sources+[ROOT/'envs/lock-2026-09-08.txt',ROOT/'config/protocol_v2.yml']:
            archive.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
    artefacts={}
    for p in [ru,ru.with_suffix('.html'),en,en.with_suffix('.html')]:
        d=sha256(p);artefacts[str(p.relative_to(ROOT))]=d;p.with_name(p.name+'.sha256').write_text(d+'  '+p.name+'\n')
    outputs={p.name:sha256(p) for p in out.iterdir() if p.is_file()}
    for n,d in outputs.items():(out/(n+'.sha256')).write_text(d+'  '+n+'\n')
    manifest=dict(run_id=runid,analysis='independent exploratory guide off-target atlas',
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        git_tracked_changes_at_start=True,git_status_at_start=status,
        source_revision_note='Original repository .git is read-only; source hashes pin this run exactly; commit attempt failed and is recorded',
        protocol_sha256=sha256(ROOT/'config/protocol_v2.yml'),parameters=PARAMETERS,
        inputs=checked,outputs=outputs,artefacts=artefacts,scan_manifest=str((scan/'manifest.json').relative_to(ROOT)),
        scan_manifest_sha256=sha256(scan/'manifest.json'),notebook_source_sha256=rhash,english_source_sha256=ehash,
        russian_cells=rcells,english_cells=ecells,english_check_files=len(names),english_byte_match=True,
        notebook_executor=os.environ.get('OGFG_ATLAS_EXECUTOR','inprocess'),
        executor_note='Supported ipykernel in-process Jupyter message backend; ordinary nbclient transport blocked by socket permissions',
        slurm_job_id=os.environ['SLURM_JOB_ID'],host=socket.gethostname(),cpus_allowed=8,memory_limit_bytes=34359738368,
        scanner_threads=4,scan_peak_rss_mib=json.loads((scan/'manifest.json').read_text())['peak_rss_mib'],
        kernel_peak_rss_note='Scan has a separate measured process RSS; notebook kernel resource use is not inferred from runner RSS',
        runner_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        env_lock_sha256=sha256(ROOT/'envs/lock-2026-09-08.txt'),python=sys.executable,
        package_versions={p:importlib.metadata.version(p) for p in ['numpy','scipy','pandas','nbclient','nbconvert','nbformat','matplotlib']},
        started_utc=started.isoformat(),finished_utc=datetime.now(timezone.utc).isoformat(),decision='docs/decisions/033-guide-offtarget-atlas.md')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    (out/'manifest.json.sha256').write_text(sha256(out/'manifest.json')+'  manifest.json\n')
    with (ROOT/'results/RUNS.md').open('a') as f:f.write(f'\n- [{runid}](runs/{runid}/manifest.json): independent off-target atlas, all guides, separate NGG/NAG, composition nulls, response joins; both languages reproduce {len(names)} CSV/PNG outputs.\n')
    print('COMPLETE',runid,flush=True)

if __name__=='__main__':main()
