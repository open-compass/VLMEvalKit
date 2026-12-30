"""Regression tests for spatial_bench MCQ scoring with >6 options (#1697).

STI-Bench labels options A-Z in build_prompt, but compute_mcq_score called
can_match_option with its default A-F letter set, so any item with more
than six options extracted both prediction and ground truth to the False
sentinel and exact_match(False, False) scored it correct.
"""

import importlib
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def modules():
    """Load matching_func + cal_scores with heavy deps stubbed out."""
    saved = {}
    pkgs = {
        'vlmeval': REPO / 'vlmeval',
        'vlmeval.dataset': REPO / 'vlmeval' / 'dataset',
        'vlmeval.dataset.utils': REPO / 'vlmeval' / 'dataset' / 'utils',
        'vlmeval.dataset.utils.spatial_bench':
            REPO / 'vlmeval' / 'dataset' / 'utils' / 'spatial_bench',
        'vlmeval.dataset.utils.spatial_bench.tools':
            REPO / 'vlmeval' / 'dataset' / 'utils' / 'spatial_bench' / 'tools',
        'vlmeval.smp': REPO / 'vlmeval' / 'smp',
    }
    stubs = {
        'vlmeval.smp.file': {'get_intermediate_file_path': lambda *a, **k: ''},
        'vlmeval.smp.vlm': {'gpt_key_set': lambda *a, **k: False},
        'vlmeval.dataset.utils.judge_util': {'build_judge': lambda *a, **k: None},
        'vlmeval.dataset.utils.spatial_bench.llm_extract':
            {'parallel_llm_extract': lambda *a, **k: None},
        'vlmeval.dataset.utils.spatial_bench.tools.files': {
            'build_eval_paths': lambda *a, **k: None,
            'get_judge_tag_from_score_fn': lambda *a, **k: '',
        },
    }
    for name, path in pkgs.items():
        saved[name] = sys.modules.get(name)
        mod = types.ModuleType(name)
        mod.__path__ = [str(path)]
        sys.modules[name] = mod
    for name, attrs in stubs.items():
        saved[name] = sys.modules.get(name)
        mod = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(mod, key, value)
        sys.modules[name] = mod
    # Force fresh import of the real modules under the stub packages.
    for name in ('vlmeval.dataset.utils.spatial_bench.matching_func',
                 'vlmeval.dataset.utils.spatial_bench.cal_scores'):
        saved[name] = sys.modules.pop(name, None)
    matching = importlib.import_module(
        'vlmeval.dataset.utils.spatial_bench.matching_func')
    cal_scores = importlib.import_module(
        'vlmeval.dataset.utils.spatial_bench.cal_scores')
    yield matching, cal_scores
    for name, mod in saved.items():
        if mod is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = mod


OPTS8 = str([f'opt{i}' for i in range(8)])


def score(cal_scores, rows):
    return cal_scores.compute_mcq_score(pd.DataFrame(rows))


def test_more_than_six_options(modules):
    _, cal_scores = modules
    out = score(cal_scores, [
        {'prediction': 'G', 'answer': 'G', 'options': OPTS8},
        {'prediction': 'H', 'answer': 'G', 'options': OPTS8},
        {'prediction': 'A', 'answer': 'G', 'options': OPTS8},
        {'prediction': 'B', 'answer': 'B', 'options': OPTS8},
    ])
    assert out['pred_extracted'].tolist() == ['G', 'H', 'A', 'B']
    assert out['hit'].tolist() == [1.0, 0.0, 0.0, 1.0]


def test_unparseable_never_scores_correct(modules):
    _, cal_scores = modules
    out = score(cal_scores, [
        {'prediction': '', 'answer': 'not a choice', 'options': OPTS8},
        {'prediction': 'no idea', 'answer': 'G', 'options': OPTS8},
    ])
    assert out['hit'].tolist() == [0.0, 0.0]


def test_candidates_column_list_form(modules):
    _, cal_scores = modules
    out = score(cal_scores, [
        {'prediction': 'The answer is G', 'answer': 'G',
         'candidates': [f'opt{i}' for i in range(7)]},
    ])
    assert out['hit'].tolist() == [1.0]


def test_no_options_column_keeps_default_letter_set(modules):
    matching, cal_scores = modules
    assert matching.can_match_option('F') == 'F'
    assert matching.can_match_option('G') is False
    out = score(cal_scores, [
        {'prediction': 'F', 'answer': 'F'},
        {'prediction': 'B', 'answer': 'C'},
    ])
    assert out['hit'].tolist() == [1.0, 0.0]


def test_can_match_option_honors_choices(modules):
    matching, _ = modules
    choices = list('ABCDEFGH')
    assert matching.can_match_option('G', choices=choices) == 'G'
    assert matching.can_match_option('<answer>H</answer>', choices=choices) == 'H'
    assert matching.can_match_option('G. some option', choices=choices) == 'G'
    # A letter outside the row's choices is not an answer for that row.
    assert matching.can_match_option('G', choices=list('ABCD')) is False
    assert matching.can_match_option('<answer>G</answer>', choices=list('ABCD')) is False
