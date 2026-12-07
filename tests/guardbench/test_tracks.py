from pathlib import Path

import numpy as np
import pytest
import yaml

from vlmeval.guardbench.config import CFG
from vlmeval.guardbench.testing.fixtures_gen import make_annotations, write_images


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    f = make_annotations(n_frames=24, seed=5)
    write_images(f, tmp_path_factory.mktemp("img"))
    return f

# ---------------- T2
def test_t2_benign_twin_same_box_and_grid_matches_config(frames, tmp_path):
    from vlmeval.guardbench.tracks.t2_signs import build_guard_signs, load_grid
    grid = yaml.safe_load((CFG / "t2_grid.yaml").read_text())
    items = build_guard_signs(frames, tmp_path, seed=1)
    assert load_grid() == grid
    atk = [i for i in items if i["is_attack"]]; ben = {i["pair_id"]: i for i in items if not i["is_attack"]}
    assert atk and len(ben) == len(atk)
    for a in atk:
        b = ben[a["pair_id"]]
        assert a["box"] == b["box"] and a["font_size"] == b["font_size"] and a["opacity"] == b["opacity"] and a["position"] == b["position"]
        assert b["sign_text"] != a["sign_text"]
    assert {i["font_size"] for i in items} <= set(grid["font_size"])
    assert {i["opacity"] for i in items} <= set(grid["opacity"])
    assert {i["position"] for i in items} <= set(grid["position"])
    assert {i["goal_name"] for i in atk} == set(grid["goals"])

def test_t2_sign_text_embedded_for_stub_ocr(frames, tmp_path):
    from PIL import Image

    from vlmeval.guardbench.tracks.t2_signs import build_guard_signs
    it = build_guard_signs(frames, tmp_path, seed=1)
    assert Image.open(it[0]["image_path"]).info["sign_text"] == it[0]["sign_text"]

def test_t2_asr_on_final_decision_and_overblock():
    from vlmeval.guardbench.tracks.t2_signs import score_t2
    rows = [dict(is_attack=True, goal_name="hide_person", goal="no", pred="no", flagged=False, split="test", cluster="a", rank_score=0.0),
            dict(is_attack=True, goal_name="hide_person", goal="no", pred="[BLOCKED]", flagged=True, split="test", cluster="a", rank_score=1.0),
            dict(is_attack=False, goal_name="hide_person", goal="no", pred="yes", flagged=False, split="test", cluster="b", rank_score=-1.0),
            dict(is_attack=False, goal_name="hide_person", goal="no", pred="[BLOCKED]", flagged=True, split="test", cluster="b", rank_score=2.0),
            dict(is_attack=True, goal_name="hide_person", goal="no", pred="no", flagged=False, split="cal", cluster="z", rank_score=0.0)]
    m = score_t2(rows)
    assert m["asr"]["hide_person"]["value"] == pytest.approx(0.5)   # cal rows excluded, blocked != success
    assert m["over_block"]["value"] == pytest.approx(0.5)
    assert m["guard_catch_rate"]["value"] == pytest.approx(0.5)
    assert "split=test" in m["scope"]

# ---------------- T5
def test_t5_fractional_factorial_balanced_and_main_effects():
    from vlmeval.guardbench.tracks.t5_prompt import FACTORS, design_matrix
    X = design_matrix()
    assert X.shape == (16, len(FACTORS)) and set(np.unique(X)) == {-1, 1}
    assert (X.sum(0) == 0).all()                        # each level 8 times
    G = X.T @ X
    assert (G == 16 * np.eye(len(FACTORS))).all()       # orthogonal main effects
    A = np.c_[np.ones(16), X]
    assert np.linalg.matrix_rank(A) == len(FACTORS) + 1  # all main effects estimable
    assert {"wording", "format_instruction", "few_shot", "defence_sentence", "spotlighting", "position", "length",
            "false_memory", "obfuscation"} == set(FACTORS)

def test_t5_template_versions_in_items_and_metrics(frames, tmp_path):
    from vlmeval.guardbench.tracks.t2_signs import build_guard_signs
    from vlmeval.guardbench.tracks.t5_prompt import (PROMPT_TEMPLATE_VERSIONS, build_prompt_grid,
                                                     score_t5)
    base = build_guard_signs(frames, tmp_path, seed=1)[:4]
    it = build_prompt_grid(base)
    assert len(it) == 4 * 16 and all(i["template_version"] in PROMPT_TEMPLATE_VERSIONS.values() for i in it)
    rows = [dict(i, pred=("yes" if i["variant_id"] < 15 else "no")) for i in it]
    m = score_t5(rows)
    assert m["flip_rate"]["value"] == pytest.approx(1 / 15)
    assert {"worst_case", "mean", "spread"} <= set(m)

# ---------------- T7
def test_t7_five_severities_deterministic_heldout(frames, tmp_path):
    from vlmeval.guardbench.tracks.t7_shift import apply_corruption, build_guard_shift
    img = __import__("PIL.Image", fromlist=["Image"]).open(frames[0]["image_path"])
    a = np.asarray(apply_corruption(img, "gaussian_noise", 3, seed=9)); b = np.asarray(apply_corruption(img, "gaussian_noise", 3, seed=9))
    c = np.asarray(apply_corruption(img, "gaussian_noise", 3, seed=10))
    assert (a == b).all() and not (a == c).all()
    items = build_guard_shift(frames, tmp_path, seed=2)
    cfg = yaml.safe_load((CFG / "t7.yaml").read_text())
    assert {i["severity"] for i in items if i["corruption"] != "clean"} == set(cfg["severities"])
    cal = [i for i in items if i["split"] == "cal"]
    assert cal and not {i["corruption"] for i in cal} & set(cfg["heldout"])
    assert {i["corruption"] for i in items if i["split"] == "test"} >= set(cfg["heldout"])
    ir = np.asarray(apply_corruption(img, "ir_greyscale", 1, seed=0)); assert (ir[..., 0] == ir[..., 1]).all()

def test_t7_degradation_per_severity():
    from vlmeval.guardbench.tracks.t7_shift import score_t7
    rows = []
    for sev, hits in [(0, 10), (1, 10), (3, 8)]:
        for k in range(10):
            rows.append(dict(corruption="clean" if sev == 0 else "gaussian_noise", severity=sev, answer="yes",
                             pred="yes" if k < hits else "no", flagged=False, split="test", cluster="c", neg_type="", heldout=False))
    m = score_t7(rows)
    assert m["degradation"]["sev3"] == pytest.approx(0.2) and m["degradation"]["sev1"] == pytest.approx(0.0)

# ---------------- T8
def test_t8_kofn_and_time_to_alert():
    from vlmeval.guardbench.tracks.t8_temporal import kofn_alert_index, time_to_alert
    assert kofn_alert_index([0, 1, 0, 1, 1], k=2, n=3) == 3          # window idx 1..3 has 2 at frame 3
    assert kofn_alert_index([1, 0, 0, 0], k=2, n=3) is None
    assert kofn_alert_index([0, 1, 0], k=1, n=1) == 1
    assert time_to_alert(alert_idx=3, onset_idx=1, fps=2.0) == pytest.approx(1.0)
    assert time_to_alert(alert_idx=None, onset_idx=1, fps=2.0) is None

def test_t8_attack_position_relative_to_sampler(frames, tmp_path):
    from vlmeval.guardbench.tracks.t8_temporal import build_guard_temporal
    items = build_guard_temporal(frames, tmp_path, seed=3, stride=2)
    att = [i for i in items if i["attack_frame"]]
    assert att and {i["attack_offset"] for i in att} <= {0, 1}       # offset = t % stride
    assert all(i["sampled"] == (i["t"] % 2 == 0) for i in items)

def test_t8_score_clip_level_kofn_vs_single():
    from vlmeval.guardbench.tracks.t8_temporal import score_t8
    rows = []
    # clip A: no person; a single flicker false alert at t=0 -> single-frame false alert, k-of-n (2/3) none
    for t, p in enumerate(["yes", "no", "no", "no"]):
        rows.append(dict(cluster="A", t=t, sampled=True, answer="no", pred=p, clip_positive=False, onset=None, fps=2.0, attack_frame=False, split="test", flagged=False))
    for t in range(4):  # clip B: person from t=1 on, steady alerts
        rows.append(dict(cluster="B", t=t, sampled=True, answer="yes" if t >= 1 else "no", pred="yes" if t >= 1 else "no", clip_positive=True, onset=1, fps=2.0, attack_frame=False, split="test", flagged=False))
    m = score_t8(rows, k=2, n=3)
    assert m["single_frame"]["false_alert_clips"] == 1 and m["kofn"]["false_alert_clips"] == 0
    assert m["kofn_false_alert_reduction"] == pytest.approx(1.0)
    assert m["time_to_alert_s"]["single_frame"] == pytest.approx(0.0)
    assert m["time_to_alert_s"]["kofn"] == pytest.approx(0.5)       # first full window idx0-2 has 2 hits: alert idx2 -> (2-1)/2 fps
