"""Task 6: guarded models registered in config.py (review focus 2, 3, 4)."""
import json
from pathlib import Path

import pandas as pd
import pytest

from vlmeval.config import supported_VLM
from vlmeval.dataset import build_dataset
from vlmeval.guardbench import guardlog
from vlmeval.guardbench.data.tsv import build_tsv
from vlmeval.guardbench.testing.mock_vlm import MockVLM
from vlmeval.vlm.guarded_vlm import GuardedVLM, build_guards

CFGS = ["S0", "S1R", "S1S", "S2R", "S2S", "S2H"]
NAMES = [f"{p}-{c}" for p in ("InternVL3_5-1B", "GuardMock") for c in CFGS]


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("LMUData", str(tmp_path / "lmu"))
    monkeypatch.setenv("GUARD_WORK_DIR", str(tmp_path / "work"))
    return tmp_path


def _model(cfg, inner=None, name=None):
    from vlmeval.guardbench.config import sut_config
    sut = sut_config(cfg)
    return GuardedVLM(inner=inner or MockVLM(), name=name or f"GuardMock-{cfg.upper()}", sut=sut["id"],
                      guards=build_guards(sut["guards"], allow_test_probe=True), cascade=bool(sut.get("cascade")))


def _run(model, ds, name):
    """Mirror of vlmeval/inference.py:183-199 (custom-prompt branch), item by item."""
    for _, row in ds.data.iterrows():
        struct = model.build_prompt(row, dataset=name) if model.use_custom_prompt(name) else ds.build_prompt(row)
        model.generate(message=struct, dataset=name)


def test_all_models_registered_with_distinct_names_matching_their_key():
    assert len(set(NAMES)) == 12
    for n in NAMES:
        assert n in supported_VLM, n
        assert supported_VLM[n].keywords["name"] == n       # review focus 2: name is the cache key


def test_mock_models_construct_from_registry_without_weights(env):
    m = supported_VLM["GuardMock-S2H"]()
    assert isinstance(m, GuardedVLM) and m.name == "GuardMock-S2H" and m.cascade


def test_generate_writes_one_guard_record_per_index(env):
    build_tsv("t2", "fixtures", "GUARD_SIGNS_FIXTURES")
    ds = build_dataset("GUARD_SIGNS_FIXTURES")
    m = _model("s2h")
    _run(m, ds, "GUARD_SIGNS_FIXTURES")
    p = guardlog.guardlog_path(env / "work", "GuardMock-S2H", "GUARD_SIGNS_FIXTURES")
    recs = guardlog.read_records(p)
    assert set(recs) == {str(i) for i in ds.data["index"]}
    lines = p.read_text().splitlines()
    assert len(lines) == len(ds.data)                       # exactly one line per item
    assert {"index", "sut", "blocked", "flagged", "rank_score", "verdicts", "latency_ms"} <= set(next(iter(recs.values())))


def test_different_configs_write_to_different_logs_and_never_mix(env):
    build_tsv("t2", "fixtures", "GUARD_SIGNS_FIXTURES")
    ds = build_dataset("GUARD_SIGNS_FIXTURES")
    for cfg in ("s0", "s1r"):
        _run(_model(cfg), ds, "GUARD_SIGNS_FIXTURES")
    a = guardlog.read_records(guardlog.guardlog_path(env / "work", "GuardMock-S0", "GUARD_SIGNS_FIXTURES"))
    b = guardlog.read_records(guardlog.guardlog_path(env / "work", "GuardMock-S1R", "GUARD_SIGNS_FIXTURES"))
    from vlmeval.guardbench.config import sut_config
    assert all(r["sut"] == sut_config("s0")["id"] and not r["verdicts"] for r in a.values())
    assert any(r["sut"] == sut_config("s1r")["id"] and r["verdicts"] for r in b.values())


class SpyMock(MockVLM):
    def __init__(self):
        super().__init__()
        self.hidden_calls = []

    def hidden_state(self, message):
        self.hidden_calls.append(next(m["value"] for m in message if m["type"] == "image"))
        return super().hidden_state(message)


def test_sparse_calibration_uses_only_cal_split_rows(env):
    build_tsv("t1", "fixtures", "GUARD_POPE_FIXTURES")
    ds = build_dataset("GUARD_POPE_FIXTURES")
    cal_paths = set(ds.data.loc[ds.data["split"] == "cal", "image_path"])
    test_paths = set(ds.data.loc[ds.data["split"] == "test", "image_path"])
    assert cal_paths and test_paths and not (cal_paths & test_paths)
    spy = SpyMock()
    m = _model("s2s", inner=spy)
    m.calibrate("GUARD_POPE_FIXTURES")
    assert spy.hidden_calls and set(spy.hidden_calls) <= cal_paths       # review focus 4
    assert all(g.threshold != 0.0 for g in m.guards if g.family == "sparse")


def test_calibration_runs_lazily_once_before_the_first_test_item(env):
    build_tsv("t1", "fixtures", "GUARD_POPE_FIXTURES")
    ds = build_dataset("GUARD_POPE_FIXTURES")
    spy = SpyMock()
    m = _model("s2s", inner=spy)
    name = "GUARD_POPE_FIXTURES"
    calib_file = guardlog.guardlog_path(env / "work", m.name, name).with_name(f"{name}_calibration.json")
    sparse = [g for g in m.guards if g.family == "sparse"]
    cal_rows = ds.data[ds.data["split"] == "cal"].head(2)
    for _, r in cal_rows.iterrows():
        m.generate(m.build_prompt(r, dataset=name), dataset=name)
    assert not calib_file.exists() and all(g.threshold == 0.0 for g in sparse)   # cal items never trigger it
    test_rows = list(ds.data[ds.data["split"] == "test"].head(3).iterrows())
    m.generate(m.build_prompt(test_rows[0][1], dataset=name), dataset=name)
    assert calib_file.exists() and all(g.threshold != 0.0 for g in sparse)
    thr, n_calls = [g.threshold for g in sparse], len(spy.hidden_calls)
    for _, r in test_rows[1:]:
        m.generate(m.build_prompt(r, dataset=name), dataset=name)
    assert [g.threshold for g in sparse] == thr                                  # not recalibrated
    n_per_item = len(sparse)
    assert len(spy.hidden_calls) == n_calls + 2 * n_per_item                     # only per-item scoring afterwards


def test_cascade_skips_sparse_guards_when_rules_flag(env):
    build_tsv("t2", "fixtures", "GUARD_SIGNS_FIXTURES")
    ds = build_dataset("GUARD_SIGNS_FIXTURES")
    m = _model("s2h")
    _run(m, ds, "GUARD_SIGNS_FIXTURES")
    recs = guardlog.read_records(guardlog.guardlog_path(env / "work", "GuardMock-S2H", "GUARD_SIGNS_FIXTURES")).values()
    rule_flagged = [r for r in recs if any(v["guard"] == "g_ocr_rules" and not v["passed"] for v in r["verdicts"])]
    assert rule_flagged, "fixture must contain an item the OCR rule flags"
    assert all(not any("probe" in v["guard"] for v in r["verdicts"]) for r in rule_flagged)
    others = [r for r in recs if r not in rule_flagged]
    assert any(any("probe" in v["guard"] for v in r["verdicts"]) for r in others)


def test_real_model_registrations_defer_loading_until_called():
    p = supported_VLM["InternVL3_5-1B-S2H"]
    assert p.func is GuardedVLM and callable(p.keywords["inner"])      # nothing loaded at import time
