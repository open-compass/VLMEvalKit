"""Regression tests for spatial matching in CGAVCounting."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest


@pytest.fixture
def counting(monkeypatch):
    # Load the evaluator without importing the model registry.
    smp = types.ModuleType('vlmeval.smp')
    smp.load = None
    monkeypatch.setitem(sys.modules, 'vlmeval.smp', smp)
    path = Path(__file__).resolve().parents[1] / 'vlmeval/dataset/CGAVCounting/utils.py'
    spec = importlib.util.spec_from_file_location('counting', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_greedy_matching_scores_each_pair_once(counting):
    scores = [[0.8, 0.7, 0.7], [0.9, 0.2, 0.3]]
    calls = []

    def iou(i, j):
        calls.append((i, j))
        return scores[i][j]

    # Take the global maximum, then the first unassigned pair among the ties.
    assert counting.greedy_matching([0, 1], [0, 1, 2], iou) == [(1, 0), (0, 1)]
    assert len(calls) == len(set(calls)) == 6


def test_greedy_matching_disjoint_and_empty(counting):
    assert counting.greedy_matching([1, 2, 3], [4, 5], lambda x, y: 0) == [(0, 0), (1, 1)]
    assert counting.greedy_matching([], [1], counting.compute_sIoU) == []
    assert counting.greedy_matching([1], [], counting.compute_sIoU) == []


def test_spatial_score_matches_boxes_within_frames(counting):
    a, b = [0, 0, 4, 4], [8, 8, 9, 9]
    gt = [(0, a), (0, b), (1, a)]
    pred = [(0, b), (0, a)]
    assert counting.compute_cluster_pair_wcs(gt, pred, 'sIoU') == 0.5
