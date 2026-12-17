"""Verify explicit runner-only hash transitions caused by the 2026-09-09 move.

Data, results, numerical modules and settings still require their recorded bytes.
An approved runner transition must match both hashes and its archived Git source.
New verification manifests record current inputs and the historical differences.
"""
import hashlib
import json
from pathlib import Path
import subprocess

from .manifest import sha256_file

RUNNERS = {'scripts/10_run_panel.py', 'scripts/11_render_seventh_notebook.py',
           'scripts/12_check_panel.py', 'scripts/13_run_guide_transfer.py',
           'scripts/14_render_eighth_notebook.py', 'scripts/15_check_guide_transfer.py'}


def verify_inputs(root: Path, expected: dict):
    migration_path = root / 'docs/layout_migration_v1.json'
    migration = json.loads(migration_path.read_text())
    actual, transitions = {}, {}
    for relative, recorded in expected.items():
        current = sha256_file(root / relative)
        actual[relative] = current
        if current == recorded:
            continue
        change = migration['runner_transitions'].get(relative)
        if relative not in RUNNERS or not change or (change['before_sha256'], change['after_sha256']) != (recorded, current):
            raise ValueError(f'Changed input outside the recorded layout migration: {relative}')
        archived = subprocess.check_output(['git', 'show', migration['source_commit'] + ':' + change['old_path']], cwd=root)
        if hashlib.sha256(archived).hexdigest() != recorded:
            raise ValueError(f'Archived runner does not match recorded input: {relative}')
        transitions[relative] = dict(recorded_sha256=recorded, current_sha256=current,
                                    source_commit=migration['source_commit'], archived_path=change['old_path'])
    for relative in ['src/ogfg/layout.py', 'docs/layout_migration_v1.json']:
        actual[relative] = sha256_file(root / relative)
    return actual, transitions
