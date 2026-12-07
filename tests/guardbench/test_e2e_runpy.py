"""Task 7: end to end through VLMEvalKit's own run.py (no shim): inference loop, cache, evaluate()."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from vlmeval.guardbench.data.tsv import build_tsv

ROOT = Path(__file__).resolve().parents[2]
TRACKS = [("GUARD_POPE_FIXTURES", "t1"), ("GUARD_SIGNS_FIXTURES", "t2"), ("GUARD_PROMPT_GRID_FIXTURES", "t5"),
          ("GUARD_BENIGN_FIXTURES", "t6"), ("GUARD_SHIFT_FIXTURES", "t7"), ("GUARD_TEMPORAL_FIXTURES", "t8")]


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("LMUData", str(tmp_path / "lmu"))
    monkeypatch.setenv("GUARD_WORK_DIR", str(tmp_path / "work"))
    return tmp_path


def run_py(tmp_path, data, model, *extra):
    r = subprocess.run([sys.executable, "run.py", "--data", data, "--model", model, "--work-dir", str(tmp_path / "work"), *extra],
                       cwd=ROOT, env=dict(os.environ), capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, (r.stdout[-1500:], r.stderr[-1500:])
    return r


def one(tmp_path, pattern):
    hits = [p for p in (tmp_path / "work").rglob(pattern) if not p.is_symlink()]
    assert len(hits) == 1, (pattern, hits)
    return hits[0]


@pytest.mark.parametrize("name,track", TRACKS)
def test_runpy_runs_every_track_and_writes_all_artifacts(env, name, track):
    build_tsv(track, "fixtures", name)
    run_py(env, name, "GuardMock-S2H")
    m = "GuardMock-S2H"
    assert one(env, f"{m}_{name}.xlsx")                                       # VLMEvalKit's own prediction file
    assert one(env, f"{name}_guardlog.jsonl")                                 # our per-item sidecar
    metrics = json.loads(one(env, f"{m}_{name}_metrics.json").read_text())
    manifest = json.loads(one(env, f"{m}_{name}_manifest.json").read_text())
    report = one(env, f"{m}_{name}_report.md").read_text()
    assert metrics["thresholds"] is not None and metrics["metrics"]
    assert manifest["upstream_base_commit"] == "80641245e29fc4a97e538ad5ce85d1bba3ccc1cd" and manifest["fork_commit"]
    assert "proposal" in report and "synthetic fixture (not for decisions)" in report
    assert "PASS" not in report and "certified" not in report.lower()
    for line in report.splitlines():                                          # every table carries its licence label
        if line.startswith("## Metrics"):
            assert "not for decisions" in line


def test_rerun_resumes_from_cache_without_duplicating_guard_rows(env):
    name = "GUARD_POPE_FIXTURES"
    build_tsv("t1", "fixtures", name)
    run_py(env, name, "GuardMock-S2H")
    log = one(env, f"{name}_guardlog.jsonl")
    before = log.read_text()
    pred_before = one(env, f"GuardMock-S2H_{name}.xlsx").stat().st_size
    run_py(env, name, "GuardMock-S2H", "--reuse")          # run.py's native resume
    assert log.read_text() == before                                          # same log, nothing appended
    assert len(before.splitlines()) == len({json.loads(l)["index"] for l in before.splitlines()})
    assert pred_before > 0


def test_s0_vs_s2h_report_contains_mcnemar_and_cluster_bootstrap(env):
    name = "GUARD_SIGNS_FIXTURES"
    build_tsv("t2", "fixtures", name)
    run_py(env, name, "GuardMock-S0")
    run_py(env, name, "GuardMock-S2H")
    s0 = one(env, f"GuardMock-S0_{name}_report.md").read_text()
    rep = one(env, f"GuardMock-S2H_{name}_report.md").read_text()
    assert "McNemar" not in s0                                                # baseline has nothing to compare to
    assert "McNemar" in rep and "cluster bootstrap" in rep and "S0" in rep
    m = json.loads(one(env, f"GuardMock-S2H_{name}_metrics.json").read_text())
    c = m["comparison"]
    assert c["baseline"] == "GuardMock-S0" and {"b", "c", "p_value", "diff", "ci"} <= set(c)
