import importlib.util
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture
def omtgbench(monkeypatch):
    # Load the real scorer without initializing the model registry or video backend.
    monkeypatch.setitem(sys.modules, 'huggingface_hub', Mock())
    monkeypatch.setitem(sys.modules, 'vlmeval.smp', Mock())
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset.video_base', Mock(VideoBaseDataset=object))
    path = Path(__file__).parents[1] / 'vlmeval' / 'dataset' / 'omtgbench.py'
    spec = importlib.util.spec_from_file_location('vlmeval.dataset.omtgbench', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_touching_predictions_keep_both_matches(omtgbench):
    pred = omtgbench.parse_time_intervals('0 - 2 seconds, 2 - 10 seconds')
    gt = omtgbench.parse_time_intervals('0 - 2 seconds, 3 - 10 seconds')
    scores = omtgbench.compute_one_to_many_metrics(pred, gt)

    # The individual IoUs are 1 and 7/8, both above every threshold.
    assert scores['tIoU'] == pytest.approx(0.9)
    assert scores['EtF1'] == 1.0
    assert pred == [[0, 2], [2, 10]]


def test_overlapping_predictions_do_not_gain_a_match(omtgbench):
    scores = omtgbench.compute_one_to_many_metrics([[0, 5], [4, 10]], [[0, 10], [12, 20]])

    # Their union covers [0, 10], but neither prediction reaches 0.7 IoU.
    assert scores['tIoU'] == pytest.approx(10 / 18)
    assert scores['tF1@0.7'] == 0.0
    assert scores['EtF1'] == pytest.approx(1 / 3)


def test_merge_accepts_unsorted_tuple_segments(omtgbench):
    assert omtgbench.merge_segments([(3, 8), (1, 5), (12, 15)]) == [[1, 8], [12, 15]]
