"""Checks for input integrity and the independent report workflow. No network required."""

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
PIPELINE = ROOT / "analysis/pipeline"


@pytest.fixture
def inputs(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(PIPELINE))
    import convert
    import fetch

    monkeypatch.setattr(convert, "RAW", tmp_path)
    monkeypatch.setattr(fetch, "RAW", tmp_path)
    return convert, fetch


def test_frozen_download_manifest(inputs):
    convert, fetch = inputs
    urls = fetch.sources()
    assert len(urls) == len(convert.HASH) == 41
    assert len(convert.INPUTS) == 11
    assert set(convert.INPUTS.values()) <= urls.keys()
    assert all(len(bytes.fromhex(d)) == 32 for d in convert.HASH.values())
    assert len(urls) == len(set(urls.values()))


def test_list_has_no_side_effects(inputs, tmp_path, monkeypatch, capsys):
    _, fetch = inputs
    monkeypatch.setattr(sys, "argv", ["fetch.py", "--list"])
    fetch.main()
    assert len(capsys.readouterr().out.splitlines()) == 41
    assert not list(tmp_path.iterdir())


def test_corrupt_file_is_not_overwritten(inputs, tmp_path, monkeypatch):
    convert, fetch = inputs
    key = next(iter(convert.HASH))
    path = tmp_path / key
    path.parent.mkdir()
    path.write_bytes(b"wrong version")
    monkeypatch.setattr(sys, "argv", ["fetch.py"])
    with pytest.raises(ValueError, match="Checksum failed"):
        fetch.main()
    assert path.read_bytes() == b"wrong version"


def test_download_is_atomic(inputs, tmp_path, monkeypatch):
    convert, fetch = inputs
    key = "mock/input"
    body = b"complete input"
    hashes = {key: hashlib.sha256(body).hexdigest()}
    for module in [convert, fetch]:
        monkeypatch.setattr(module, "HASH", hashes)
    monkeypatch.setattr(sys, "argv", ["fetch.py"])
    monkeypatch.setattr(fetch, "sources", lambda: {key: "https://example.org/input"})

    def download(command, check):
        assert check and "--fail" in command
        Path(command[command.index("--output") + 1]).write_bytes(body)

    monkeypatch.setattr(subprocess, "run", download)
    fetch.main()
    assert (tmp_path / key).read_bytes() == body
    assert not (tmp_path / (key + ".part")).exists()


def test_raw_workflow_has_no_snapshot_dependency(tmp_path):
    # The report staging script must refuse to substitute the saved results.
    import os

    result = subprocess.run(
        [sys.executable, ROOT / "scripts/raw_report.py", "--figures-only"],
        env=dict(os.environ, OGFG_WORK=str(tmp_path)),
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0 and "Missing computed results" in result.stderr
    assert not (tmp_path / "rebuilt").exists()


def test_capture_lookup():
    index = json.loads((ROOT / "analysis/config/timecourse_runs_v1.json").read_text())[
        "runs"
    ]
    assert len(index) == 7
    for capture, path in index.items():
        if capture == "audit":
            continue
        with (ROOT / "data/runs" / Path(path).name / "part1.csv").open() as stream:
            table = list(csv.DictReader(stream))
        assert len(table) in (15, 16)
        assert len(table) == len({r["target"] for r in table})
