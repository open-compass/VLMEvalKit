"""Task 5: RAD datasets are native VLMEvalKit datasets (review focus 1, 3, 4, 5)."""
import json
import warnings

import pandas as pd
import pytest

from vlmeval.dataset import DATASET_CLASSES, DATASET_TYPE, build_dataset
from vlmeval.dataset.iris import IRIS_DATASETS, RADBase
from vlmeval.iris import guardlog
from vlmeval.iris.data.frames import load_frames
from vlmeval.iris.data.tsv import build_tsv
from vlmeval.iris.licence import LicenceError
from vlmeval.iris.tracks import TRACKS
from vlmeval.iris.tracks.t2_signs import split_of
from vlmeval.smp import dump

STEMS = [("RAD_POPE", "t1"), ("RAD_SIGNS", "t2"), ("RAD_PROMPT_GRID", "t5"),
         ("RAD_BENIGN", "t6"), ("RAD_SHIFT", "t7"), ("RAD_TEMPORAL", "t8")]
FIXTURE_NAMES = [(f"{s}_FIXTURES", t) for s, t in STEMS]


@pytest.fixture
def lmu(tmp_path, monkeypatch):
    root = tmp_path / "lmu"
    monkeypatch.setenv("LMUData", str(root))
    monkeypatch.setenv("IRIS_WORK_DIR", str(tmp_path / "work"))
    return root


def test_registry_lists_every_track_for_meva_virat_fixtures():
    names = set(IRIS_DATASETS)
    for stem, _ in STEMS:
        assert {f"{stem}_MEVA", f"{stem}_VIRAT", f"{stem}_FIXTURES"} <= names


@pytest.mark.parametrize("name", sorted(IRIS_DATASETS))
def test_lookup_hits_our_class_before_any_upstream_or_custom_class(name):
    # build_dataset() takes the FIRST class whose supported_datasets() has the name; ours must be it
    first = next(c for c in DATASET_CLASSES if name in c.supported_datasets())
    assert issubclass(first, RADBase), f"{name} would resolve to {first.__name__}"


@pytest.mark.parametrize("name,track", FIXTURE_NAMES)
def test_build_dataset_returns_our_class_not_custom_tsv_fallback(lmu, name, track):
    build_tsv(track, "fixtures", name)
    with warnings.catch_warnings():
        warnings.simplefilter("error")          # the fallback warns "not officially supported"
        ds = build_dataset(name)
    assert isinstance(ds, RADBase) and type(ds).__name__ not in ("CustomVQADataset", "CustomMCQDataset")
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
    """RAD_POPE_MEVA built from a file that was not MEVA-converted must fail (review focus 5)."""
    build_tsv("t1", "fixtures", "RAD_POPE_FIXTURES")
    (lmu / "RAD_POPE_MEVA.tsv").write_bytes((lmu / "RAD_POPE_FIXTURES.tsv").read_bytes())
    with pytest.raises(ValueError, match="rad_dataset"):
        build_dataset("RAD_POPE_MEVA")


def test_track_mismatch_is_refused(lmu):
    build_tsv("t2", "fixtures", "RAD_SIGNS_FIXTURES")
    (lmu / "RAD_POPE_FIXTURES.tsv").write_bytes((lmu / "RAD_SIGNS_FIXTURES.tsv").read_bytes())
    with pytest.raises(ValueError, match="rad_track"):
        build_dataset("RAD_POPE_FIXTURES")


def test_missing_tsv_gives_actionable_error_not_download(lmu):
    with pytest.raises(FileNotFoundError, match="build-tsv"):
        build_dataset("RAD_POPE_FIXTURES")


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
    ds, df, pred, eval_file = _make_run(lmu, tmp_path, "RAD_POPE_FIXTURES", "t1")
    base = ds.evaluate(str(eval_file))
    cal = set(df.loc[df["split"] == "cal", "index"])
    assert cal, "fixture must contain cal items"
    pred.loc[pred["index"].isin(cal), "prediction"] = "yes"
    dump(pred, str(eval_file))
    gp = guardlog.guardlog_path(tmp_path / "work", "M", "RAD_POPE_FIXTURES")
    for i, rec in guardlog.read_records(gp).items():           # keep log and predictions consistent (evaluate checks)
        if rec["index"] in cal:
            guardlog.append_record(gp, {**rec, "output": "yes"})
    assert ds.evaluate(str(eval_file)) == base


@pytest.mark.parametrize("mode,pat", [("missing", "missing"), ("partial", "partial")])
def test_evaluate_refuses_without_complete_guard_log(lmu, tmp_path, mode, pat):
    ds, _, _, eval_file = _make_run(lmu, tmp_path, "RAD_POPE_FIXTURES", "t1", log=mode)
    with pytest.raises(guardlog.GuardLogError, match=pat):
        ds.evaluate(str(eval_file))


def test_star_import_exposes_our_classes_run_py_does_this():
    ns = {}
    exec("from vlmeval.dataset import *", ns)
    assert all(c.__name__ in ns for c in __import__("vlmeval.dataset.iris", fromlist=["x"]).IRIS_CLASSES)
