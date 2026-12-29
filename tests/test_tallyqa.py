"""Regression tests for TallyQA's 0-20 count parser."""

import runpy
from pathlib import Path

import pytest

_MODULE = Path(__file__).resolve().parents[1] / 'vlmeval/dataset/utils/tallyqa.py'
extract_count = runpy.run_path(str(_MODULE))['extract_count_from_prediction']


@pytest.mark.parametrize('prediction', ['−2', 'Count: −12', '1,000', 'There are 20,000 people.', '2,500,000'])
def test_out_of_range_counts(prediction):
    assert extract_count(prediction) is None


@pytest.mark.parametrize('prediction, expected', [
    ('−0', 0),
    ('-2', None),
    ('20.5', None),
    ('20', 20),
    ('1,2', 1),
    ('1, 2', 1),
    ('1, 200', 1),
    ('1,2,3', 1),
    ('1,20', 1),
    ('10, 11, 12', 10),
    ('Out of 1,000 seats, four are taken.', 4),
    ('Count: 3, with one hidden.', 3),
])
def test_count_boundaries(prediction, expected):
    assert extract_count(prediction) == expected
