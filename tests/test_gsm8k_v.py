import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import pandas as pd
import pytest


@pytest.fixture(scope='module')
def gsm8k_v():
    # Bypass model registration, but use the real dataset, file readers and scorer.
    packages = {}
    for name in ['vlmeval', 'vlmeval.dataset', 'vlmeval.dataset.utils']:
        package = ModuleType(name)
        package.__path__ = [str(Path(__file__).resolve().parents[1].joinpath(*name.split('.')))]
        packages[name] = package
    with patch.dict(sys.modules, packages):
        from vlmeval.dataset import gsm8k_v
        yield gsm8k_v


@pytest.mark.parametrize('fmt', ['xlsx', 'tsv', 'json'])
def test_gsm8k_v_all_modes_preserve_predictions(tmp_path, monkeypatch, fmt, gsm8k_v):
    monkeypatch.setenv('PRED_FORMAT', fmt)
    dataset = gsm8k_v.GSM8KVDataset.__new__(gsm8k_v.GSM8KVDataset)
    dataset.mode = 'all'
    dataset.modes_to_eval = ['text_only', 'visual_explicit', 'visual_implicit']
    rows = pd.DataFrame({
        'index': range(6),
        'answer': [0, 5, 0, 5, 0, 5],
        'prediction': [0, 5, 0, 4, 1, 4],
    })
    path = tmp_path / f'predictions.{fmt}'
    gsm8k_v.dump(rows, str(path))
    original = path.read_bytes()

    scores = dataset.evaluate(str(path))

    assert path.read_bytes() == original
    for mode, correct in zip(dataset.modes_to_eval, [2, 1, 0]):
        assert scores[f'{mode}_Correct'] == correct
        assert scores[f'{mode}_Overall'] == correct / 2
        assert (tmp_path / f'predictions_{mode}_score.csv').is_file()
        assert (tmp_path / f'predictions_{mode}_detailed.xlsx').is_file()


def test_gsm8k_v_missing_predictions_are_not_zero(tmp_path, gsm8k_v):
    path = str(tmp_path / 'predictions.json')
    rows = pd.DataFrame({
        'index': [0, 1, 2],
        'answer': [0, 0, 1234],
        'prediction': [None, 'FINAL ANSWER: 0', 'FINAL ANSWER: 1,234'],
    })
    gsm8k_v.dump(rows, path)
    scores = gsm8k_v.evaluate_gsm8k_v(path)
    assert scores['Correct'] == 2
    assert scores['Total'] == 3
