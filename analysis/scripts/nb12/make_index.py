"""Pin the stage-4 runs that notebook 12 reads: the cohort audit and one completed run per capture, with manifest hashes.

    micromamba run -n ogfg python scripts/nb12/make_index.py audit=<run_id> K562_Day14_CRISPRi=<run_id> \
        K562_Day14_mock_mixed=<run_id> K562_Day7=<run_id> K562_Day10=<run_id> A549_Day7=<run_id> K562_Day4=<run_id>

The audit and the Day-14 bridge are required. A capture that was not computed is left out; notebook 12 then shows its
matrix column as `not done`. Every pinned run must be completed, of the expected analysis, with every output equal to
its recorded hash; the audit must have passed and the Day-14 run must have passed its bridge.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KEYS = ["audit", "K562_Day14_CRISPRi", "K562_Day14_mock_mixed", "K562_Day7", "K562_Day10", "A549_Day7", "K562_Day4"]
REQUIRED = {"audit", "K562_Day14_CRISPRi"}


def main(pairs):
    runs, hashes = {}, {}
    for pair in pairs:
        key, run_id = pair.split("=", 1)
        assert key in KEYS, f"unknown key {key}"
        folder = Path("results/runs") / run_id
        manifest = json.loads((ROOT / folder / "manifest.json").read_text())
        expected = "timecourse_audit_v1" if key == "audit" else f"timecourse_{key}"
        assert manifest["status"] == "completed" and manifest["analysis"] == expected, (key, manifest["status"], manifest["analysis"])
        if key == "audit":
            assert manifest.get("passed") is True, "the cohort audit did not pass"
        if key == "K562_Day14_CRISPRi":
            assert manifest.get("bridge_passed") is True, "the Day-14 bridge did not pass"
        for relative, digest in manifest["outputs"].items():
            assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == digest, relative
        runs[key] = str(folder)
        hashes[key] = hashlib.sha256((ROOT / folder / "manifest.json").read_bytes()).hexdigest()
    assert REQUIRED <= set(runs), f"missing {sorted(REQUIRED - set(runs))}"
    audited = set(json.loads((ROOT / runs["audit"] / "manifest.json").read_text())["parameters"]["captures"])
    for key in set(runs) - REQUIRED - {"K562_Day14_mock_mixed"}:
        assert key in audited, f"{key} is not covered by the pinned audit"
    index = {"protocol": "docs/protocol/timecourse-replication-v1.md",
             "runs": {k: runs[k] for k in KEYS if k in runs},
             "manifest_sha256": {k: hashes[k] for k in KEYS if k in hashes},
             "not_done": [k for k in KEYS if k not in runs]}
    (ROOT / "config/timecourse_runs_v1.json").write_text(json.dumps(index, indent=1) + "\n")
    print(json.dumps(index, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
