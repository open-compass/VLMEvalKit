"""Regression tests for SlideVQA answer scoring."""

import runpy
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest


@pytest.fixture
def get_f1(monkeypatch):
    # Load the scorer without importing the model registry or an image backend.
    root = Path(__file__).resolve().parents[1]
    for name in ('vlmeval', 'vlmeval.dataset', 'vlmeval.dataset.utils'):
        package = ModuleType(name)
        package.__path__ = [str(root.joinpath(*name.split('.')))]
        monkeypatch.setitem(sys.modules, name, package)
    for name in ('vlmeval.smp', 'vlmeval.dataset.utils.judge_cache', 'vlmeval.dataset.utils.judge_util',
                 'vlmeval.dataset.image_base', 'vlmeval.dataset.mmlongbenchdoc'):
        monkeypatch.setitem(sys.modules, name, Mock())
    sys.modules['vlmeval.dataset.image_base'].ImageBaseDataset = object
    return runpy.run_module('vlmeval.dataset.slidevqa')['get_f1']


@pytest.mark.parametrize('answer, prediction, expected', [
    ('blue', 'blue blue blue', 0.5),
    ('red blue', 'red red', 0.5),
    ('red red blue', 'red red green', 2 / 3),
    ('red red', 'red red', 1.0),
    ('blue', 'red', 0.0),
    ('', '', 0.0),
])
def test_token_f1(get_f1, answer, prediction, expected):
    assert get_f1(answer, prediction) == pytest.approx(expected)
