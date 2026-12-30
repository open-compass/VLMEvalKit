"""Hand-computed checks of the temporal grounding diagnostics (centred IoU and the whole-video floor)."""
import importlib.util
import os

import pytest

_PATH = os.path.join(os.path.dirname(__file__), '..', 'vlmeval', 'dataset', 'utils', 'temporal_grounding.py')
_spec = importlib.util.spec_from_file_location('temporal_grounding', _PATH)
tg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tg)


def test_centred_iou():
    assert tg.centred_iou((10, 20), (12, 18), 100) == 1.0  # same centre: the length is ignored
    assert tg.centred_iou((-4, 2), (0, 10), 100) == pytest.approx(0.4)  # window [-6, 4] clipped to [0, 4]
    assert tg.centred_iou((95, 99), (0, 10), 100) == 0.0
    assert tg.centred_iou((5, 5), (0, 10), 100) == 0.0  # empty prediction
    assert tg.centred_iou(None, (0, 10), 100) == 0.0


def test_floor_metrics():
    # two queries in 100 s videos: gt [0, 25] and [50, 100]; predictions [0, 50] and none
    rows = [((0.0, 50.0), [0.0, 25.0], 100.0), (None, [50.0, 100.0], 100.0)]
    miou = 100 * (0.5 + 0.0) / 2
    m = tg.floor_metrics(rows, miou)
    assert m['whole_video_floor_mIoU'] == pytest.approx(100 * (0.25 + 0.5) / 2)
    assert m['floor_norm_mIoU'] == pytest.approx((25 - 37.5) / (100 - 37.5))
    assert m['cIoU'] == pytest.approx(100 * (12.5 / 37.5 + 0.0) / 2)  # window [12.5, 37.5] vs [0, 25]
    assert m['pred_share'] == pytest.approx(50.0)
    assert m['len_err'] == pytest.approx(abs(__import__('math').log(2)))
