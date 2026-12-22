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


@pytest.mark.parametrize('metric,prediction,reference,expected', [
    ('vqa_evaluation', 'ONE two three four five', 'one two three four five', 1),
    ('vqa_evaluation', 'cats', 'catz', 0),
    ('vqa_evaluation', 'invoice 271', 271, 1),
    ('cn_vqa_evaluation', '上海 外滩', '上海外滩', 1),
    ('cn_vqa_evaluation', '甲,乙,丙,丁', '甲,乙,丙,戊', 6 / 7),
    ('vqa_evaluation_case_sensitive', 'AbC', 'abc', 0),
    ('vqa_evaluation_case_sensitive', 'one two three four five', 'one two three four five', 1),
])
def test_scalar_reference_has_the_same_score_as_a_single_item_list(
        metrics, metric, prediction, reference, expected):
    score = getattr(metrics, metric)
    assert score(prediction, [reference]) == pytest.approx(expected)
    assert score(prediction, reference) == pytest.approx(expected)


def test_vqa_reference_values_are_not_rewritten(metrics):
    answers = [77, 'alternative']
    assert metrics.vqa_evaluation('77', answers) == 1
    assert answers == [77, 'alternative']


def test_blank_or_missing_references_do_not_award_credit(metrics):
    assert metrics.vqa_evaluation('a different word', [None, '  ', 'target']) == 0
    assert metrics.cn_vqa_evaluation('正确', [None, '正确']) == 1
    assert metrics.vqa_evaluation_case_sensitive('ABC', []) == 0
