"""Exercise the OCRBench v2 metrics without importing model backends."""
import importlib.util
from pathlib import Path

import pytest


@pytest.fixture(scope='module')
def metrics():
    path = Path(__file__).resolve().parents[1] / 'vlmeval/dataset/utils/Ocrbench_v2/vqa_metric.py'
    spec = importlib.util.spec_from_file_location('ocrbench_v2_vqa', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('prediction,reference,method,expected', [
    ('I see 12 signs', '12', 'exact match', 1),
    ('12', 12, 'exact match', 1),
    (12, ['12'], 'exact match', 1),
    ('9 objects', '10', 'regression', 0.9),
    (9, [10], 'regression', 0.9),
    ('5', '10', 'regression', 0),
    ('no digits', [10], 'regression', 0),
    (float('nan'), ['12'], 'exact match', 0),
    ('13', ['', None], 'exact match', 0),
    ('9', ['unknown', 10], 'regression', 0.9),
    ('1', [0], 'regression', 0),
])
def test_counting_inputs(metrics, prediction, reference, method, expected):
    assert metrics.counting_evaluation(prediction, reference, method) == expected


def test_counting_uses_best_reference_without_mutating_it(metrics):
    answers = [10, 7]
    assert metrics.counting_evaluation('7', answers, 'regression') == 1
    assert answers == [10, 7]


def test_counting_runaway_digits_do_not_interrupt_scoring(metrics):
    assert metrics.counting_evaluation('9' * 5000, [10], 'regression') == 0
