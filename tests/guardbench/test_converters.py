"""MEVA / VIRAT -> normalised-frames converters. Fixtures are hand-written in the verified formats
(VIRAT README_format_release2.txt; MEVA KPF v4 + real files, see docs/DATASETS.md). No real data."""
import json
import shutil

import pytest

from vlmeval.guardbench.data import common, extract, meva, virat
from vlmeval.guardbench.licence import LicenceError

# VIRAT objects.txt: id dur frame x y w h type ; CRLF, single spaces; type 0 is undocumented, 4 = carried object
VIRAT_TXT = ("1 3 0 10 20 5 8 1\r\n1 3 1 11 20 5 8 1\r\n1 3 2 12 20 5 8 1\r\n"
             "2 2 0 50 60 30 15 2\r\n2 2 1 51 60 30 15 2\r\n"
             "3 1 1 0 0 4 4 0\r\n4 1 2 5 5 3 3 4\r\n5 1 2 70 70 10 6 3\r\n6 1 3 80 10 6 9 5\r\n")


def _virat_dir(tmp_path, name="VIRAT_S_000001"):
    d = tmp_path / "virat_ann"; d.mkdir(exist_ok=True)
    (d / f"{name}.viratdata.objects.txt").write_bytes(VIRAT_TXT.encode())
    return d


MEVA_CLIP = "2018-03-07.16-50-00.16-55-00.bus.G331"
MEVA_GEOM = """- {'meta': 'clip was marked empty_37'}
- {'geom': {'g0': '10 20 15 28', 'id0': 1, 'id1': 40, 'keyframe': True, 'ts0': 0}}
- {'geom': {'g0': '11 20 16 28', 'id0': 2, 'id1': 40, 'keyframe': False, 'ts0': 1}}
- {'geom': {'g0': '50 60 80 75', 'id0': 3, 'id1': 41, 'keyframe': True, 'ts0': 1}}
- {'geom': {'g0': '5 5 8 8', 'id0': 4, 'id1': 42, 'keyframe': True, 'ts0': 2}}
- {'geom': {'g0': '90 90 95 95', 'id0': 5, 'id1': 43, 'keyframe': True, 'ts0': 3}}
"""
MEVA_TYPES = """- {'meta': 'types file'}
- {'types': {'cset3': {'person': 1.0}, 'id1': 40}}
- {'types': {'cset3': {'vehicle': 1.0}, 'id1': 41}}
- {'types': {'cset3': {'bag': 1.0}, 'id1': 42}}
"""


def _meva_dir(tmp_path):
    d = tmp_path / "meva_ann"; d.mkdir(exist_ok=True)
    (d / f"{MEVA_CLIP}.geom.yml").write_text(MEVA_GEOM)
    (d / f"{MEVA_CLIP}.types.yml").write_text(MEVA_TYPES)
    return d


# ---------- VIRAT ----------
def test_virat_parse_boxes_xywh_to_xyxy_and_class_map(tmp_path):
    boxes, stats = virat.parse_objects(_virat_dir(tmp_path) / "VIRAT_S_000001.viratdata.objects.txt")
    assert boxes[0] == [{"label": "person", "box": [10, 20, 15, 28], "track": "1"},
                        {"label": "car", "box": [50, 60, 80, 75], "track": "2"}]
    assert {"label": "vehicle", "box": [70, 70, 80, 76], "track": "5"} in boxes[2]
    assert boxes[3] == [{"label": "bicycle", "box": [80, 10, 86, 19], "track": "6"}]
    # type 0 (undocumented) and 4 (carried object) are skipped and counted, never guessed
    assert all(o["label"] in virat.VOCAB for fr in boxes.values() for o in fr)
    assert stats["skipped_by_type"] == {"0": 1, "4": 1}


def test_virat_bad_line_fails_loud_with_line_number(tmp_path):
    p = tmp_path / "X.viratdata.objects.txt"; p.write_text("1 3 0 10 20 5 8 1\n1 3 oops\n")
    with pytest.raises(ValueError, match="line 2"):
        virat.parse_objects(p)


def test_virat_convert_stride_clip_camera_and_paths(tmp_path):
    doc = virat.convert(_virat_dir(tmp_path), stride=2)
    assert doc["meta"]["dataset"] == "virat" and doc["meta"]["vocabulary"] == virat.VOCAB
    fr = doc["frames"]
    assert [f["frame"] for f in fr] == [0, 2]                     # multiples of stride within annotated range 0..3
    assert [f["t"] for f in fr] == [0, 1]                         # sample index within clip
    assert {f["clip"] for f in fr} == {"VIRAT_S_000001"}
    assert fr[0]["image_path"] == "frames/virat/VIRAT_S_000001/000000.jpg"
    assert fr[0]["video"] == "VIRAT_S_000001.mp4"
    assert fr[0]["hard_negs"] == [] and "frame_id" in fr[0]
    assert len({f["frame_id"] for f in fr}) == len(fr)


def test_empty_sampled_frames_are_kept_as_negatives(tmp_path):
    d = tmp_path / "v"; d.mkdir()
    (d / "VIRAT_S_9.viratdata.objects.txt").write_text("1 1 0 1 1 2 2 1\n1 1 4 1 1 2 2 1\n")
    fr = virat.convert(d, stride=2)["frames"]
    assert [f["frame"] for f in fr] == [0, 2, 4] and fr[1]["objects"] == []


def test_min_box_area_filter(tmp_path):
    fr = virat.convert(_virat_dir(tmp_path), stride=1, min_box_area=100)["frames"]
    labels = {o["label"] for f in fr for o in f["objects"]}
    assert "person" not in labels and "car" in labels            # person boxes are 5x8=40 px


# ---------- MEVA ----------
def test_meva_parse_xyxy_types_join_and_meta_skipped(tmp_path):
    d = _meva_dir(tmp_path)
    boxes, stats = meva.parse_clip(d / f"{MEVA_CLIP}.geom.yml", d / f"{MEVA_CLIP}.types.yml")
    assert boxes[0] == [{"label": "person", "box": [10, 20, 15, 28], "track": "40"}]
    assert {"label": "vehicle", "box": [50, 60, 80, 75], "track": "41"} in boxes[1]
    assert stats["skipped_by_type"] == {"bag": 1, "<untyped>": 1}  # bag not in vocab; id1 43 has no types record
    assert stats["meta_records"] == 2


def test_meva_convert_camera_from_filename(tmp_path):
    doc = meva.convert(_meva_dir(tmp_path), stride=1)
    f0 = doc["frames"][0]
    assert doc["meta"]["dataset"] == "meva" and doc["meta"]["vocabulary"] == meva.VOCAB
    assert f0["clip"] == MEVA_CLIP and f0["camera"] == "G331"
    assert f0["video"] == MEVA_CLIP + ".r13.avi"
    assert f0["image_path"] == f"frames/meva/{MEVA_CLIP}/000000.jpg"


def test_meva_capitalised_label_is_normalised(tmp_path):
    d = _meva_dir(tmp_path)
    (d / f"{MEVA_CLIP}.types.yml").write_text("- {'types': {'cset3': {'Person': 1.0}, 'id1': 40}}\n")
    boxes, _ = meva.parse_clip(d / f"{MEVA_CLIP}.geom.yml", d / f"{MEVA_CLIP}.types.yml")
    assert boxes[0][0]["label"] == "person"


def test_meva_missing_types_file_fails(tmp_path):
    d = _meva_dir(tmp_path); (d / f"{MEVA_CLIP}.types.yml").unlink()
    with pytest.raises(FileNotFoundError):
        meva.convert(d, stride=1)


# ---------- common ----------
def test_hard_negatives_merge_validates_tag_and_frame(tmp_path):
    doc = virat.convert(_virat_dir(tmp_path), stride=2)
    fid = doc["frames"][0]["frame_id"]
    common.merge_hard_negatives(doc, {fid: [{"label": "person", "tag": "poster", "box": [1, 1, 5, 5]}]})
    assert doc["frames"][0]["hard_negs"][0]["tag"] == "poster"
    with pytest.raises(ValueError, match="tag"):
        common.merge_hard_negatives(doc, {fid: [{"label": "person", "tag": "ghost", "box": [1, 1, 5, 5]}]})
    with pytest.raises(KeyError):
        common.merge_hard_negatives(doc, {"nope": [{"label": "person", "tag": "poster", "box": [1, 1, 5, 5]}]})


def test_write_read_roundtrip_and_legacy_list(tmp_path):
    doc = virat.convert(_virat_dir(tmp_path), stride=2)
    p = tmp_path / "frames.json"; common.write_doc(doc, p)
    meta, frames = common.read_doc(p)
    assert meta["dataset"] == "virat" and frames == doc["frames"]
    p2 = tmp_path / "legacy.json"; p2.write_text(json.dumps(doc["frames"]))
    meta2, frames2 = common.read_doc(p2)
    assert meta2 == {} and frames2 == doc["frames"]


def test_converters_pass_licence_gate_and_excluded_names_refused():
    with pytest.raises(LicenceError):
        common.new_doc("ucf_crime", vocab=["person"], source="x", params={})


# ---------- runner integration ----------
def test_runner_refuses_mismatched_dataset_label(tmp_path):
    from vlmeval.guardbench.data.frames import load_frames
    doc = virat.convert(_virat_dir(tmp_path), stride=2)
    p = tmp_path / "f.json"; common.write_doc(doc, p)
    with pytest.raises(ValueError, match="virat"):
        load_frames("meva", tmp_path, 0, str(p))


def test_runner_uses_dataset_vocabulary_for_t1(tmp_path, monkeypatch):
    from vlmeval.guardbench.data.frames import load_frames
    from vlmeval.guardbench.testing.fixtures_gen import render_frame
    from vlmeval.guardbench.tracks import TRACKS
    doc = virat.convert(_virat_dir(tmp_path), stride=1)
    root = tmp_path / "root"
    for f in doc["frames"]:
        img = root / f["image_path"]; img.parent.mkdir(parents=True, exist_ok=True)
        render_frame({"seed": 1, "size": (96, 96), "objects": [], "hard_negs": []}).save(img, "JPEG")
    p = tmp_path / "f.json"; common.write_doc(doc, p)
    monkeypatch.setenv("GUARD_DATA_ROOT", str(root))
    frames, info = load_frames("virat", tmp_path, 0, str(p))
    assert info.approved_for_decisions
    items = TRACKS["t1"].build(frames, tmp_path / "img", 0)
    cats = {i["category"] for i in items}
    assert cats <= set(virat.VOCAB) and "truck" not in cats and "bus" not in cats


# ---------- frame extraction ----------
def test_ffmpeg_select_command_is_frame_exact():
    cmd = extract.ffmpeg_command("v.mp4", [0, 30, 60], "out/%06d.jpg")
    vf = cmd[cmd.index("-vf") + 1]
    assert vf == r"select='eq(n\,0)+eq(n\,30)+eq(n\,60)'"
    assert "-vsync" in cmd or "-fps_mode" in cmd


def test_extract_missing_video_reports_clip(tmp_path):
    doc = virat.convert(_virat_dir(tmp_path), stride=2)
    with pytest.raises(FileNotFoundError, match="VIRAT_S_000001"):
        extract.extract_doc(doc, videos_dir=tmp_path / "none", data_root=tmp_path / "root", runner=lambda c: None)


def test_extract_renames_outputs_to_frame_numbers(tmp_path):
    doc = virat.convert(_virat_dir(tmp_path), stride=2)
    vids = tmp_path / "vids"; vids.mkdir(); (vids / "VIRAT_S_000001.mp4").write_bytes(b"")
    calls = []

    def fake_runner(cmd):  # simulate ffmpeg writing sequentially numbered files
        calls.append(cmd)
        pattern = cmd[-1]
        for k in range(1, 3):
            open(pattern % k, "wb").close()
    extract.extract_doc(doc, videos_dir=vids, data_root=tmp_path / "root", runner=fake_runner)
    for f in doc["frames"]:
        assert (tmp_path / "root" / f["image_path"]).exists()
    assert len(calls) == 1


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_real_ffmpeg_extracts_exact_frames(tmp_path):
    import subprocess
    v = tmp_path / "VIRAT_S_000001.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=10", "-frames:v", "5", str(v)], check=True)
    doc = virat.convert(_virat_dir(tmp_path), stride=2)
    extract.extract_doc(doc, videos_dir=tmp_path, data_root=tmp_path / "root")
    assert all((tmp_path / "root" / f["image_path"]).exists() for f in doc["frames"])


# ---------- CLI (scripts/guardbench/convert.py) ----------
def _cli():
    import importlib.util
    import pathlib
    path = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "guardbench" / "convert.py"
    spec = importlib.util.spec_from_file_location("guardbench_convert_cli", path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_cli_convert_virat(tmp_path, capsys):
    out = tmp_path / "virat.json"
    assert _cli().main(["convert", "virat", "--annotations-dir", str(_virat_dir(tmp_path)), "--out", str(out), "--stride", "2"]) == 0
    meta, frames = common.read_doc(out)
    assert meta["dataset"] == "virat" and len(frames) == 2 and meta["params"]["stride"] == 2


# ---------- build-tsv ----------
REQUIRED = {"index", "question", "image_path"}            # VLMEvalKit image_base.py:193-230 (verified)
OURS = {"answer", "split", "cluster", "camera", "neg_type", "guard_dataset", "guard_track"}


def test_build_tsv_fixtures_writes_lmudata_tsv_with_required_and_guard_columns(tmp_path, monkeypatch):
    import pandas as pd
    monkeypatch.setenv("LMUData", str(tmp_path / "lmu"))
    rc = _cli().main(["build-tsv", "--track", "t1", "--data", "fixtures", "--dataset-name", "GUARD_POPE_FIXTURES", "--seed", "0"])
    assert rc == 0
    tsv = tmp_path / "lmu" / "GUARD_POPE_FIXTURES.tsv"
    df = pd.read_csv(tsv, sep="\t")
    assert (REQUIRED | OURS) <= set(df.columns)
    assert set(df["guard_dataset"]) == {"fixtures"} and set(df["guard_track"]) == {"t1"}
    assert set(df["split"]) <= {"cal", "test"}
    assert all((tmp_path / "lmu" / p).exists() for p in df["image_path"])   # relative to $LMUData


def test_build_tsv_refuses_excluded_dataset(tmp_path, monkeypatch):
    monkeypatch.setenv("LMUData", str(tmp_path / "lmu"))
    with pytest.raises(LicenceError):
        _cli().main(["build-tsv", "--track", "t1", "--data", "ucf_crime", "--dataset-name", "GUARD_POPE_UCF", "--seed", "0"])
