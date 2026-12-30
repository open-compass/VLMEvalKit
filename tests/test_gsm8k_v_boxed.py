"""Regression tests for boxed numerical answers in GSM8K-V."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture()
def extract_answer(monkeypatch):
    # Exercise the parser without importing model backends or doing file I/O.
    smp = SimpleNamespace(dump=None, load=None, get_intermediate_file_path=None)
    monkeypatch.setitem(sys.modules, 'vlmeval.smp', smp)
    path = Path(__file__).resolve().parents[1] / 'vlmeval/dataset/utils/gsm8k_v.py'
    return runpy.run_path(str(path))['extract_numerical_answer']


@pytest.mark.parametrize('reply, expected', [
    (r'$\boxed{12}$ pencils, split among 3 children.', 12),
    (r'$\boxed{1,200}$ (check: 12 times 100).', 1200),
    (r'$\boxed{2}$, corrected to $\boxed{-1/2}$ after step 3.', -0.5),
    (r'$\boxed{12}$ Final Answer: 15', 15),
])
def test_boxed_number_precedes_fallback(extract_answer, reply, expected):
    assert extract_answer(reply) == expected
