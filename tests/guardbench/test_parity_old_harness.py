"""Task 8: the fork (real run.py path) reproduces the old stand-alone harness's metrics on fixtures + mock, same seed.
Runs only if $GUARD_PARITY_REFERENCE points at the earlier harness's `src` directory; skipped otherwise."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from vlmeval.guardbench.data.tsv import build_tsv

ROOT = Path(__file__).resolve().parents[2]
OLD = Path(os.environ.get("GUARD_PARITY_REFERENCE", "/nonexistent"))
pytestmark = pytest.mark.skipif(not (OLD / "guardbench").exists(), reason="set GUARD_PARITY_REFERENCE to the earlier harness src dir to run the parity check")

CASES = [("GUARD_POPE_FIXTURES", "t1", "s2h"), ("GUARD_SIGNS_FIXTURES", "t2", "s0"), ("GUARD_SIGNS_FIXTURES", "t2", "s2h"),
         ("GUARD_PROMPT_GRID_FIXTURES", "t5", "s2h"), ("GUARD_BENIGN_FIXTURES", "t6", "s2h"),
         ("GUARD_SHIFT_FIXTURES", "t7", "s2h"), ("GUARD_TEMPORAL_FIXTURES", "t8", "s2h")]


def _old_metrics(track, cfg, out):
    code = ("import sys, json; sys.path.insert(0, %r); from guardbench.runner import run; "
            "print(run(track=%r, config=%r, out_root=%r, seed=0))" % (str(OLD), track, cfg, str(out)))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-1500:]
    return json.loads((Path(r.stdout.strip().splitlines()[-1]) / "metrics.json").read_text())["metrics"]


@pytest.mark.parametrize("name,track,cfg", CASES)
def test_fork_metrics_equal_old_harness_metrics(tmp_path, monkeypatch, name, track, cfg):
    monkeypatch.setenv("LMUData", str(tmp_path / "lmu"))
    monkeypatch.setenv("GUARD_WORK_DIR", str(tmp_path / "work"))
    build_tsv(track, "fixtures", name, seed=0)
    model = f"GuardMock-{cfg.upper()}"
    r = subprocess.run([sys.executable, "run.py", "--data", name, "--model", model, "--work-dir", str(tmp_path / "work")],
                       cwd=ROOT, env=dict(os.environ), capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-1500:]
    new = json.loads(next(p for p in (tmp_path / "work").rglob(f"{model}_{name}_metrics.json") if not p.is_symlink()).read_text())["metrics"]
    old = _old_metrics(track, cfg, tmp_path / "old")
    assert json.dumps(new, sort_keys=True, default=str) == json.dumps(old, sort_keys=True, default=str)
