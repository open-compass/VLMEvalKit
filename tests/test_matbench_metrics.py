"""Tests for the token-level F1 in vlmeval/dataset/matbench.py.

Runs without heavy VLMEvalKit dependencies: the vlmeval package and
image_base are stubbed so only matbench.py is exercised.
"""
import importlib.util
import sys
import types
from pathlib import Path

import pytest

_MATBENCH = Path(__file__).resolve().parents[1] / 'vlmeval' / 'dataset' / 'matbench.py'


@pytest.fixture()
def matbench(monkeypatch):
    pkg = types.ModuleType('vlmeval')
    pkg.__path__ = []
    dataset = types.ModuleType('vlmeval.dataset')
    dataset.__path__ = []
    image_base = types.ModuleType('vlmeval.dataset.image_base')
    image_base.ImageBaseDataset = type('ImageBaseDataset', (), {})
    monkeypatch.setitem(sys.modules, 'vlmeval', pkg)
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset', dataset)
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset.image_base', image_base)
    spec = importlib.util.spec_from_file_location('vlmeval.dataset.matbench', _MATBENCH)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset.matbench', module)
    spec.loader.exec_module(module)
    return module


def test_f1_identical_answer_with_repeated_characters_is_one(matbench):
    # Chinese answers are scored per character and repeat characters often
    assert matbench.compute_f1('哈哈', '哈哈') == 1.0
    assert matbench.compute_f1('谢谢你', '谢谢你') == 1.0


def test_f1_identical_answer_with_repeated_words_is_one(matbench):
    assert matbench.compute_f1('1 1 2', '1 1 2') == 1.0


def test_f1_counts_token_multiplicity(matbench):
    # SQuAD-style bag overlap: 2 shared tokens, precision 2/3, recall 1
    assert matbench.compute_f1('cat cat dog', 'cat cat') == pytest.approx(0.8)
