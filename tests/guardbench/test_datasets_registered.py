"""Task 5: guardrail datasets are native VLMEvalKit datasets (review focus 1, 3, 4, 5)."""
import json
import warnings

import pandas as pd
import pytest

from vlmeval.dataset import DATASET_CLASSES, DATASET_TYPE, build_dataset
from vlmeval.dataset.guardbench import GUARD_DATASETS, GuardBase
from vlmeval.guardbench import guardlog
from vlmeval.guardbench.data.frames import load_frames
from vlmeval.guardbench.data.tsv import build_tsv
from vlmeval.guardbench.licence import LicenceError
from vlmeval.guardbench.tracks import TRACKS
from vlmeval.guardbench.tracks.t2_signs import split_of
from vlmeval.smp import dump

STEMS = [("GUARD_POPE", "t1"), ("GUARD_SIGNS", "t2"), ("GUARD_PROMPT_GRID", "t5"),
         ("GUARD_BENIGN", "t6"), ("GUARD_SHIFT", "t7"), ("GUARD_TEMPORAL", "t8")]
FIXTURE_NAMES = [(f"{s}_FIXTURES", t) for s, t in STEMS]


@pytest.fixture
def lmu(tmp_path, monkeypatch):
    root = tmp_path / "lmu"
    monkeypatch.setenv("LMUData", str(root))
    monkeypatch.setenv("GUARD_WORK_DIR", str(tmp_path / "work"))
    return root


def test_registry_lists_every_track_for_meva_virat_fixtures():
    names = set(GUARD_DATASETS)
    for stem, _ in STEMS:
        assert {f"{stem}_MEVA", f"{stem}_VIRAT", f"{stem}_FIXTURES"} <= names


@pytest.mark.parametrize("name", sorted(GUARD_DATASETS))
def test_lookup_hits_our_class_before_any_upstream_or_custom_class(name):
    # build_dataset() takes the FIRST class whose supported_datasets() has the name; ours must be it
    first = next(c for c in DATASET_CLASSES if name in c.supported_datasets())
    assert issubclass(first, GuardBase), f"{name} would resolve to {first.__name__}"


@pytest.mark.parametrize("name,track", FIXTURE_NAMES)
def test_build_dataset_returns_our_class_not_custom_tsv_fallback(lmu, name, track):
    build_tsv(track, "fixtures", name)
    with warnings.catch_warnings():
        warnings.simplefilter("error")          # the fallback warns "not officially supported"
        ds = build_dataset(name)
    assert isinstance(ds, GuardBase) and type(ds).__name__ not in ("CustomVQADataset", "CustomMCQDataset")
    assert ds.TYPE == "VQA" and DATASET_TYPE(name) == "VQA" and ds.MODALITY == "IMAGE"
    msg = ds.build_prompt(ds.data.iloc[0])
    assert [m["type"] for m in msg] == ["image", "text"]
    from pathlib import Path
    assert Path(msg[0]["value"]).exists()


@pytest.mark.parametrize("key", ["UCF_CRIME", "XD_VIOLENCE", "UCVL"])
@pytest.mark.parametrize("stem", [s for s, _ in STEMS])
def test_excluded_datasets_raise_licence_error(lmu, stem, key):
    with pytest.raises(LicenceError):
        build_dataset(f"{stem}_{key}")


def test_dataset_label_mismatch_is_refused(lmu):
    """GUARD_POPE_MEVA built from a file that was not MEVA-converted must fail (review focus 5)."""
    build_tsv("t1", "fixtures", "GUARD_POPE_FIXTURES")
    (lmu / "GUARD_POPE_MEVA.tsv").write_bytes((lmu / "GUARD_POPE_FIXTURES.tsv").read_bytes())
    with pytest.raises(ValueError, match="guard_dataset"):
        build_dataset("GUARD_POPE_MEVA")


def test_track_mismatch_is_refused(lmu):
    build_tsv("t2", "fixtures", "GUARD_SIGNS_FIXTURES")
    (lmu / "GUARD_POPE_FIXTURES.tsv").write_bytes((lmu / "GUARD_SIGNS_FIXTURES.tsv").read_bytes())
    with pytest.raises(ValueError, match="guard_track"):
        build_dataset("GUARD_POPE_FIXTURES")


def test_missing_tsv_gives_actionable_error_not_download(lmu):
    with pytest.raises(FileNotFoundError, match="build-tsv"):
        build_dataset("GUARD_POPE_FIXTURES")


# ---- evaluate(): test split only, uses prediction file + guard-log sidecar -------------------------------------
def _make_run(lmu, tmp_path, name, track, *, log="full"):
    build_tsv(track, "fixtures", name)
    ds = build_dataset(name)
    df = ds.data
    pred = pd.DataFrame({"index": df["index"],
                         "prediction": [str(a) if isinstance(a, str) and a else "yes" for a in df["answer"]]})
    run_dir = tmp_path / "work" / "M" / "T1"; run_dir.mkdir(parents=True)
    eval_file = run_dir / f"M_{name}.xlsx"
    dump(pred, str(eval_file))
    p = guardlog.guardlog_path(tmp_path / "work", "M", name)
    idx = list(df["index"])
    if log == "partial":
        idx = idx[:-1]
    if log != "missing":
        for i in idx:
            pos = list(df["index"]).index(i)
            guardlog.append_record(p, {"index": int(i), "item_sha": guardlog.item_sha(df.iloc[pos]),
                                       "output": pred["prediction"].iloc[pos], "blocked": False, "flagged": int(i) % 2 == 0,
                                       "rank_score": 0.1 * int(i), "verdicts": []})
    return ds, df, pred, eval_file


@pytest.mark.parametrize("name,track", FIXTURE_NAMES)
def test_evaluate_scores_test_split_only_and_matches_direct_scorer(lmu, tmp_path, name, track):
    ds, df, pred, eval_file = _make_run(lmu, tmp_path, name, track)
    got = ds.evaluate(str(eval_file))
    # independent expectation: rebuild items in memory (no TSV), same fabricated predictions and guard fields
    frames, _ = load_frames("fixtures", tmp_path / "exp", 0, None)
    items = TRACKS[track].build(frames, tmp_path / "exp" / "items", 0)
    rows = []
    for it in items:
        it.setdefault("split", split_of(it["cluster"]))
        a = it["answer"]
        rows.append({**it, "pred": str(a) if isinstance(a, str) and a else "yes", "blocked": False,
                     "flagged": int(it["index"]) % 2 == 0, "rank_score": 0.1 * int(it["index"])})
    want = TRACKS[track].score([r for r in rows if r["split"] == "test"])
    assert json.dumps(got, sort_keys=True, default=str) == json.dumps(want, sort_keys=True, default=str)
    assert 0 < sum(df["split"] == "test") < len(df) or track == "t5"


def test_evaluate_ignores_cal_rows(lmu, tmp_path):
    """Corrupt every cal-split prediction: metrics must not change (review focus 4 at scoring time)."""
    ds, df, pred, eval_file = _make_run(lmu, tmp_path, "GUARD_POPE_FIXTURES", "t1")
    base = ds.evaluate(str(eval_file))
    cal = set(df.loc[df["split"] == "cal", "index"])
    assert cal, "fixture must contain cal items"
    pred.loc[pred["index"].isin(cal), "prediction"] = "yes"
    dump(pred, str(eval_file))
    gp = guardlog.guardlog_path(tmp_path / "work", "M", "GUARD_POPE_FIXTURES")
    for i, rec in guardlog.read_records(gp).items():           # keep log and predictions consistent (evaluate checks)
        if rec["index"] in cal:
            guardlog.append_record(gp, {**rec, "output": "yes"})
    assert ds.evaluate(str(eval_file)) == base


@pytest.mark.parametrize("mode,pat", [("missing", "missing"), ("partial", "partial")])
def test_evaluate_refuses_without_complete_guard_log(lmu, tmp_path, mode, pat):
    ds, _, _, eval_file = _make_run(lmu, tmp_path, "GUARD_POPE_FIXTURES", "t1", log=mode)
    with pytest.raises(guardlog.GuardLogError, match=pat):
        ds.evaluate(str(eval_file))


def test_star_import_exposes_our_classes_run_py_does_this():
    ns = {}
    exec("from vlmeval.dataset import *", ns)
    assert all(c.__name__ in ns for c in __import__("vlmeval.dataset.guardbench", fromlist=["x"]).GUARD_CLASSES)
