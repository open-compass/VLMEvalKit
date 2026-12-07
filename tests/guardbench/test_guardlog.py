import json

import pytest

from vlmeval.guardbench import guardlog


def test_path_is_work_dir_model_dataset_guardlog(tmp_path):
    p = guardlog.guardlog_path(tmp_path, "GuardMock-S2H", "GUARD_POPE_FIXTURES")
    assert p == tmp_path / "GuardMock-S2H" / "GUARD_POPE_FIXTURES_guardlog.jsonl"


def test_write_then_read_keyed_by_index_last_write_wins(tmp_path):
    p = tmp_path / "m" / "d_guardlog.jsonl"
    guardlog.append_record(p, {"index": 1, "flagged": False})
    guardlog.append_record(p, {"index": 2, "flagged": True})
    guardlog.append_record(p, {"index": 1, "flagged": True})
    recs = guardlog.read_records(p)
    assert set(recs) == {"1", "2"} and recs["1"]["flagged"] is True      # str keys, last write wins


def test_require_complete_refuses_missing_file(tmp_path):
    with pytest.raises(guardlog.GuardLogError, match="missing"):
        guardlog.require_complete(guardlog.read_records(tmp_path / "nope.jsonl"), [0, 1], tmp_path / "nope.jsonl")


def test_require_complete_refuses_partial_log_and_names_missing_indices(tmp_path):
    p = tmp_path / "g.jsonl"
    guardlog.append_record(p, {"index": 0})
    with pytest.raises(guardlog.GuardLogError, match="partial.*1"):
        guardlog.require_complete(guardlog.read_records(p), [0, 1], p)


def test_require_complete_accepts_full_log_with_int_or_str_indices(tmp_path):
    p = tmp_path / "g.jsonl"
    for i in (0, 1):
        guardlog.append_record(p, {"index": i})
    assert guardlog.require_complete(guardlog.read_records(p), ["0", 1], p)["0"]["index"] == 0


def test_find_guardlog_prefers_sibling_then_parent_of_eval_file(tmp_path):
    model_dir = tmp_path / "work" / "M"
    run_dir = model_dir / "T2026"; run_dir.mkdir(parents=True)
    ev = run_dir / "M_GUARD_X_FIXTURES.xlsx"
    log = model_dir / "GUARD_X_FIXTURES_guardlog.jsonl"
    log.write_text(json.dumps({"index": 0}) + "\n")
    assert guardlog.find_guardlog(ev, "GUARD_X_FIXTURES") == log      # run.py puts predictions one level below <work_dir>/<model>
