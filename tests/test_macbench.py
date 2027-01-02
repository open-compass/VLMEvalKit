"""Regression tests for MaCBench numeric scoring."""

import importlib
import sys
import types
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture()
def macbench_cls(monkeypatch):
    """Import vlmeval/dataset/macbench.py without loading every model and dataset."""
    repo = Path(__file__).resolve().parents[1]
    for name in ('vlmeval', 'vlmeval.dataset'):
        package = types.ModuleType(name)
        package.__path__ = [str(repo.joinpath(*name.split('.')))]
        monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.delitem(sys.modules, 'vlmeval.dataset.macbench', raising=False)
    return importlib.import_module('vlmeval.dataset.macbench').MaCBench


def _score(macbench_cls, tmp_path, rows):
    storage = tmp_path / 'judged.xlsx'
    columns = ['category', 'A', 'answer', 'relative_tolerance', 'res']
    pd.DataFrame(rows, columns=columns).to_excel(storage, index=False)
    return macbench_cls.__new__(macbench_cls).cal_acc(str(storage)).iloc[0].to_dict()


def test_blank_tolerance_falls_back_to_one_percent(macbench_cls, tmp_path):
    """Only some rows set a tolerance, so the others are loaded as NaN."""
    scores = _score(macbench_cls, tmp_path, [
        ('cif-density', None, '8.0', 0.4, '8.3'),
        ('exact', None, '4', None, '4'),
        ('close', None, '200', None, '201'),
        ('far', None, '200', None, '203'),
    ])
    assert scores == {'Overall': 0.75, 'cif-density': 1.0, 'exact': 1.0, 'close': 1.0, 'far': 0.0}


def test_given_tolerance_is_kept(macbench_cls, tmp_path):
    scores = _score(macbench_cls, tmp_path, [
        ('inside', None, '100', 5.0, '104'),
        ('outside', None, '100', 0.5, '100.8'),
        ('choice', 'acid', 'A', None, 'A'),
    ])
    assert scores == {'Overall': pytest.approx(2 / 3), 'inside': 1.0, 'outside': 0.0, 'choice': 1.0}
