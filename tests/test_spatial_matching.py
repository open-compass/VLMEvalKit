from pathlib import Path
from runpy import run_path

import pytest

# Load the standalone matchers without importing the model and dataset registries.
MATCHERS = run_path(str(Path(__file__).resolve().parents[1] / 'vlmeval/dataset/utils/spatial_bench/matching_func.py'))


@pytest.mark.parametrize('prediction, expected', [
    ('<think>First guess: B</think>\nD', 'D'),
    ('<think><answer>B</answer></think><answer>C</answer>', 'C'),
    ('B</THINK>\nFinal answer: C', 'C'),
    ('<think>A</think><think>B</think>**D**', 'D'),
    ('<think>B</think>I cannot tell.', False),
    ('<think>B</think> \n', 'B'),
    ('<answer>A</answer><think>guess: B', 'A'),
    ('Final answer: C', 'C'),
])
def test_spatial_option(prediction, expected):
    assert MATCHERS['can_match_option'](prediction) == expected


@pytest.mark.parametrize('prediction, expected', [
    ('<think><answer>2</answer></think>7', 7),
    ('<think><answer>2</answer></think><answer>7</answer> (2 views)', 7),
    (['<think><answer>2</answer></think>seven'], 7),
    ('<think>2</think>I cannot tell.', None),
    ('<think>2</think> \n', 2),
    ('<answer>1</answer><think>guess: 2', 1),
    ('<answer>7</answer> (2 views)', 7),
])
def test_spatial_number(prediction, expected):
    assert MATCHERS['can_match_na'](prediction) == expected
