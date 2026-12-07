"""Regression tests for the final whole-branch review (each written to fail first)."""
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from vlmeval.dataset import build_dataset
from vlmeval.guardbench import guardlog, runreport
from vlmeval.guardbench.data.tsv import build_tsv
from vlmeval.guardbench.licence import LicenceError

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("LMUData", str(tmp_path / "lmu"))
    monkeypatch.setenv("GUARD_WORK_DIR", str(tmp_path / "work"))
    return tmp_path


def test_C1_no_guard_source_file_is_git_ignored():
    files = [str(p.relative_to(ROOT)) for d in ("vlmeval/guardbench", "vlmeval/dataset/guardbench", "scripts/guardbench", "tests/guardbench", "docs/guardbench")
             for p in (ROOT / d).rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix in (".py", ".yaml", ".md")]
    assert any(f.startswith("vlmeval/guardbench/data/") for f in files)
    r = subprocess.run(["git", "check-ignore", "--no-index", *files], cwd=ROOT, capture_output=True, text=True)
    assert r.stdout.strip() == "", f"ignored by .gitignore: {r.stdout}"


def _fake_run(work, model, dataset, sut):
    d = work / model
    d.mkdir(parents=True)
    (d / f"{model}_{dataset}.xlsx").write_bytes(b"x")
    guardlog.append_record(d / f"{dataset}_guardlog.jsonl", {"index": 0, "sut": sut})


def test_I1_baseline_must_be_the_same_inner_model(env):
    ds = SimpleNamespace(dataset_name="GUARD_POPE_FIXTURES")
    _fake_run(env / "work", "InternVL3_5-1B-S0", ds.dataset_name, "S0")
    assert runreport._find_baseline(ds, "GuardMock-S2H", None) == (None, None)
    _fake_run(env / "work", "GuardMock-S0", ds.dataset_name, "S0")
    assert runreport._find_baseline(ds, "GuardMock-S2H", None)[0] == "GuardMock-S0"
    assert runreport._find_baseline(ds, "GuardMock-S0", None) == (None, None)       # S0 is never compared with itself


def _gen(env, name="GUARD_POPE_FIXTURES", track="t1", cfg="s0"):
    from vlmeval.guardbench.config import sut_config
    from vlmeval.guardbench.testing.mock_vlm import MockVLM
    from vlmeval.vlm.guarded_vlm import GuardedVLM, build_guards
    build_tsv(track, "fixtures", name)
    ds = build_dataset(name)
    sut = sut_config(cfg)
    m = GuardedVLM(inner=MockVLM(), name=f"GuardMock-{cfg.upper()}", sut=sut["id"],
                   guards=build_guards(sut["guards"], allow_test_probe=True), cascade=bool(sut.get("cascade")))
    preds = []
    for _, r in ds.data.iterrows():
        preds.append(m.generate(m.build_prompt(r, dataset=name), dataset=name))
    import pandas as pd

    from vlmeval.smp import dump
    run_dir = env / "work" / m.name / "T1"
    run_dir.mkdir(parents=True, exist_ok=True)
    ev = run_dir / f"{m.name}_{name}.xlsx"
    dump(pd.DataFrame({"index": ds.data["index"], "prediction": preds}), str(ev))
    return ds, ev, preds


def test_I3_evaluate_refuses_when_log_output_disagrees_with_prediction(env):
    import pandas as pd

    from vlmeval.smp import dump
    ds, ev, preds = _gen(env)
    ds.evaluate(str(ev))                                       # consistent run scores fine
    bad = pd.DataFrame({"index": ds.data["index"], "prediction": ["maybe"] * len(preds)})
    dump(bad, str(ev))
    with pytest.raises(guardlog.GuardLogError, match="disagree"):
        ds.evaluate(str(ev))


def test_I2_evaluate_refuses_when_items_changed_since_the_log_was_written(env):
    ds, ev, _ = _gen(env)
    ds.data.loc[ds.data.index[0], "question"] = "Is there a unicorn in the image? Answer with yes or no."
    with pytest.raises(guardlog.GuardLogError, match="different items"):
        ds.evaluate(str(ev))


def test_I3_records_carry_guard_config_fingerprint(env):
    _, ev, _ = _gen(env, cfg="s2s")
    rec = next(iter(guardlog.read_records(guardlog.find_guardlog(ev, "GUARD_POPE_FIXTURES")).values()))
    assert {"item_sha", "config"} <= set(rec) and "guards" in rec["config"]


@pytest.mark.parametrize("name", ["UCF_Crime", "GUARD_POPE_ucf_crime", "XD-Violence", "ucvl", "my_UCF-CRIME_copy"])
def test_I5_licence_gate_also_covers_names_that_reach_the_custom_fallback(env, name):
    (env / "lmu").mkdir(exist_ok=True)
    (env / "lmu" / f"{name}.tsv").write_text("index\tquestion\n0\tq\n")
    with pytest.raises(LicenceError):
        build_dataset(name)


def test_I6_evaluate_refuses_prediction_file_outside_the_work_dir(env, tmp_path):
    ds, ev, _ = _gen(env)
    other = tmp_path / "elsewhere" / "M" / "T9"
    other.mkdir(parents=True)
    moved = other / ev.name
    moved.write_bytes(ev.read_bytes())
    with pytest.raises(guardlog.GuardLogError, match="work dir"):
        ds.evaluate(str(moved))


def test_I4_report_warns_that_spotlight_is_a_noop_when_configured(env):
    ds, ev, _ = _gen(env, name="GUARD_SIGNS_FIXTURES", track="t2", cfg="s2r")
    ds.evaluate(str(ev))
    rep = (ev.parent / f"{ev.stem}_report.md").read_text()
    assert "g_spotlight" in rep and "no-op" in rep
