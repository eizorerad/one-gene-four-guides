"""Execute and export the pinned notebook 12, preserving a complete run record.

The English copy holds the same code with translated prose and printed text, so executing it must write
byte-identical tables and figures; its run directory is compared with the Russian one and then removed.
"""
import filecmp
import json
import os
from pathlib import Path
import shutil

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter
from ogfg.run_record import RunRecord

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'notebooks/12_timecourse_replication.ipynb'
ENGLISH = ROOT / 'notebooks/eng/12_timecourse_replication.ipynb'


def execute(path, out_dir):
    """Execute a notebook in place with a fixed output directory; fail on any saved error."""
    os.environ['OGFG_NB12_OUT'] = str(out_dir)
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, timeout=600, kernel_name='python3',
                   resources={'metadata': {'path': str(ROOT)}}).execute()
    nbformat.validate(nb)
    for c in nb.cells:
        if c.cell_type == 'code':
            assert c.execution_count is not None
            assert not any(o.output_type == 'error' for o in c.get('outputs', [])), path.name
    return nb


def main():
    index = json.loads((ROOT / 'config/timecourse_runs_v1.json').read_text())
    inputs = ['config/timecourse_runs_v1.json', 'config/cohort.yml',
              'docs/protocol/timecourse-replication-v1.md', 'docs/decisions/020-timecourse-replication.md']
    for key, run in index['runs'].items():
        manifest = json.loads((ROOT / run / 'manifest.json').read_text())
        inputs += [run + '/manifest.json', *manifest['outputs']]
    sources = ['scripts/34_run_twelfth_notebook.py', 'scripts/nb12/build.py', 'scripts/nb12/code.py',
               'scripts/nb12/prose_ru.md', 'scripts/nb12/prose_en.md', 'src/ogfg/run_record.py', 'src/ogfg/manifest.py',
               'notebooks/12_timecourse_replication.ipynb', 'notebooks/eng/12_timecourse_replication.ipynb']
    # The notebook is an immutable execution input for the duration of the run;
    # publish the executed copy only after RunRecord has checked input hashes.
    with RunRecord('notebook12_timecourse_replication', inputs, sources, parameters=index, seconds=1200) as run:
        nb = execute(NOTEBOOK, run.dir)
        check_dir = run.dir.with_name(run.dir.name + '_en_check')
        check_dir.mkdir()
        english = execute(ENGLISH, check_dir)
        # RunRecord owns manifest.json in the main directory; compare only what the notebook itself writes
        names = sorted(q.name for q in check_dir.iterdir())
        assert names == sorted(q.name for q in run.dir.iterdir() if q.name != 'manifest.json'), \
            'the two copies wrote different files'
        match, mismatch, errors = filecmp.cmpfiles(run.dir, check_dir, names, shallow=False)
        assert not mismatch and not errors, (mismatch, errors)
        shutil.rmtree(check_dir)
        english_path = run.dir / ('eng_' + ENGLISH.name)
        nbformat.write(english, english_path)
        english_html, _ = HTMLExporter().from_notebook_node(english)
        english_path.with_suffix('.html').write_text(english_html)
        print(f'English copy reproduced all {len(match)} tables and figures byte-for-byte.', flush=True)
        executed = run.dir / NOTEBOOK.name
        nbformat.write(nb, executed)
        html, _ = HTMLExporter().from_notebook_node(nb)
        executed.with_suffix('.html').write_text(html)
        run.finish(extra={'notebook_cells':len(nb.cells),
                          'code_cells':sum(c.cell_type == 'code' for c in nb.cells),
                          'english_check_files':len(match)})
    shutil.copyfile(executed, NOTEBOOK)
    shutil.copyfile(executed.with_suffix('.html'), NOTEBOOK.with_suffix('.html'))
    shutil.copyfile(english_path, ENGLISH)
    shutil.copyfile(english_path.with_suffix('.html'), ENGLISH.with_suffix('.html'))
    print(f'Published notebook and HTML; immutable execution: {run.dir}')


if __name__ == '__main__':
    main()
