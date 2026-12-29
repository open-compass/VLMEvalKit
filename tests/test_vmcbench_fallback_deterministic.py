"""Regression tests for the VMCBench unparsable-response fallback (#1867).

Rescoring the same predictions file must give the same score: the fallback
guess for a response that cannot be parsed is derived from a hash of
(row_key, response) instead of the unseeded global RNG.
"""

import importlib.util
import random
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    'vmcbench', REPO / 'vlmeval' / 'dataset' / 'utils' / 'vmcbench.py'
)
vmcbench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vmcbench)

CHOICES = ['A', 'B', 'C', 'D']
INDEX2ANS = {c: f'option {c}' for c in CHOICES}
UNPARSABLE = 'I cannot tell'


def parse(response, row_key=None):
    return vmcbench.parse_multi_choice_response(
        response, CHOICES, INDEX2ANS, row_key=row_key
    )


def test_unparsable_fallback_is_reproducible():
    results = {parse(UNPARSABLE, row_key=7) for _ in range(50)}
    assert len(results) == 1
    assert results.pop() in CHOICES


def test_fallback_ignores_global_random_state():
    random.seed(0)
    first = parse(UNPARSABLE, row_key=7)
    random.seed(12345)
    for _ in range(10):
        random.random()
    assert parse(UNPARSABLE, row_key=7) == first


def test_identical_responses_on_different_rows_do_not_collapse():
    picks = {parse(UNPARSABLE, row_key=i) for i in range(200)}
    assert len(picks) > 1


def test_fallback_spreads_over_options():
    picks = {parse(f'no idea {i}', row_key=i) for i in range(200)}
    assert picks == set(CHOICES)


def test_parsable_responses_unchanged():
    assert parse('(B)') == 'B'
    assert parse('The answer is C.') == 'C'
    # Last mentioned candidate wins; regression guard for the normal
    # parsing path, which this change must not alter.
    assert parse('A or B') == 'B'


def test_get_mc_score_rescoring_is_reproducible():
    rows = pd.DataFrame([
        {'index': i, 'prediction': UNPARSABLE, 'answer': 'A',
         'A': 'w', 'B': 'x', 'C': 'y', 'D': 'z'}
        for i in range(50)
    ])
    first = rows.apply(vmcbench.get_mc_score, axis=1).tolist()
    second = rows.apply(vmcbench.get_mc_score, axis=1).tolist()
    assert first == second
