"""Regression tests for the shared TimeLens and VUE-TR span parser."""

import importlib.util
from pathlib import Path

import pytest


@pytest.fixture(scope='module')
def tg():
    # Load the NumPy-only helper without importing the video/model backends.
    path = Path(__file__).resolve().parents[1] / 'vlmeval/dataset/utils/temporal_grounding.py'
    spec = importlib.util.spec_from_file_location('temporal_grounding', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('text', [
    '2 to 5, then 8-11',
    '2-5, then 8 TO 11',
])
def test_mixed_ranges_score_all_moments_in_order(tg, text):
    spans = tg.extract_time_spans(text)
    assert spans == [(2, 5), (8, 11)]
    assert tg.multi_span_iou(spans, [(2, 5), (8, 11)]) == 1.0


def test_first_span_follows_the_answer_not_timestamp_order(tg):
    spans = tg.extract_time_spans('At 18.5 to 23.0, also 2 - 4')
    assert tg.temporal_iou(spans[0], (18.5, 23.0)) == 1.0


def test_clock_times_keep_priority(tg):
    assert tg.extract_time_spans('01:02 to 01:05 (62-65 seconds)') == [(62, 65)]


def test_number_pairs_still_allow_reversed_spans(tg):
    assert tg.extract_time_spans('[[5, 2], [8.5, 11]]') == [(5, 2), (8.5, 11)]
