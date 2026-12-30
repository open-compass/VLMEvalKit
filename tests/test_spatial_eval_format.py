"""Spatial accuracy files must be readable in the selected EVAL_FORMAT."""
import json
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import pandas as pd
import pytest


@pytest.mark.parametrize('file_format', ['csv', 'json'])
def test_spatial_accuracy_format(tmp_path, monkeypatch, file_format):
    monkeypatch.setenv('EVAL_FORMAT', file_format)
    # Skip the full model and dataset registries but exercise the real scorer and file I/O.
    with patch.dict(sys.modules):
        for name in ('vlmeval', 'vlmeval.dataset', 'vlmeval.dataset.utils'):
            package = ModuleType(name)
            package.__path__ = [str(Path(__file__).resolve().parents[1].joinpath(*name.split('.')))]
            sys.modules[name] = package

        from vlmeval.dataset.utils.spatial_bench import cal_scores
        from vlmeval.smp import load

        data = pd.DataFrame({
            'index': [0, 1],
            'category': ['left', 'right'],
            'prediction': ['A', 'B'],
            'answer': ['A', 'A'],
        })
        source = tmp_path / 'predictions.csv'
        data.to_csv(source, index=False)
        cal_scores.eval_mcq_score(load_fn=load, eval_file=str(source), score_fn=cal_scores.build_mcq_score_fn())

    path = tmp_path / f'predictions_extract_matching_acc.{file_format}'
    if file_format == 'json':
        records = json.loads(path.read_text(encoding='utf-8'))
    else:
        records = pd.read_csv(path).to_dict('records')
    assert records == [{'overall': 50.0, 'left_accuracy': 100.0, 'right_accuracy': 0.0}]
