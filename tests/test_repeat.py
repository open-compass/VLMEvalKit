"""Repeat evaluation on saved prediction files, without loading the model registry."""

import importlib.util
import sys
from unittest import mock

import pandas as pd
import pytest


@pytest.fixture(scope='module', autouse=True)
def dataset_modules():
    # Load the real package paths without running the two registry initializers.
    def pop_modules():
        return {name: sys.modules.pop(name) for name in list(sys.modules) if name.split('.')[0] == 'vlmeval'}

    previous = pop_modules()
    try:
        package = importlib.util.module_from_spec(importlib.util.find_spec('vlmeval'))
        sys.modules['vlmeval'] = package
        package.dataset = importlib.util.module_from_spec(importlib.util.find_spec('vlmeval.dataset'))
        sys.modules['vlmeval.dataset'] = package.dataset
        yield
    finally:
        pop_modules()
        sys.modules.update(previous)


@pytest.mark.parametrize('fmt, layout', [('json', None), ('json', 'list'), ('json', 'split'),
                                         ('tsv', None), ('xlsx', None)])
@pytest.mark.parametrize('benchmark', ['ZEROBench', 'GDP_pdf', 'VIALS'])
def test_repeated_predictions(tmp_path, monkeypatch, fmt, layout, benchmark):
    from vlmeval.dataset import gdp_pdf, image_vqa, vials
    from vlmeval.dataset.utils.repeat import wrap_dataset_runs
    from vlmeval.smp import dump

    monkeypatch.setenv('LMUData', str(tmp_path))
    if layout:
        monkeypatch.delenv('PRED_FORMAT', raising=False)
    else:
        monkeypatch.setenv('PRED_FORMAT', fmt)
    judge = mock.Mock()
    if benchmark == 'GDP_pdf':
        cls, prediction = gdp_pdf.GDPPDF, 'green'
        judge.generate.return_value = '{"score": 1, "rationale": "correct"}'
        monkeypatch.setattr(gdp_pdf, 'build_judge', lambda **kwargs: judge)
    elif benchmark == 'VIALS':
        cls, prediction = vials.VIALS, 'ANSWER: green'
        judge.generate.return_value = '{"equivalent": true, "reasoning": "correct"}'
        monkeypatch.setattr(vials, 'build_judge', lambda **kwargs: judge)
    else:
        cls, prediction = image_vqa.ZEROBench, '{green}'

    source = pd.DataFrame([dict(
        index='q1', question='Which color?', answer='green', answers='green',
        category='colors', domain='colors', image_path='color.png',
        rubrics='[{"id":"r1","criterion":"The answer is green"}]',
    )])
    monkeypatch.setattr(cls, 'load_data', lambda self, dataset: source.copy())
    repeated = wrap_dataset_runs(cls(dataset=benchmark))
    rows = repeated.data.copy()
    rows['prediction'] = [prediction] + ['Failed to obtain answer via API.'] * (len(rows) - 1)
    path = str(tmp_path / f'predictions.{fmt}')
    dump(rows.to_dict(layout) if layout else rows, path)

    options = {'model': 'exact_matching'} if benchmark == 'ZEROBench' else {}
    scores = repeated.evaluate(path, **options)
    assert scores[f'pass@{len(rows)}'] == 1
    assert scores[f'pass^{len(rows)}'] == 0
    if benchmark != 'ZEROBench':
        judge.generate.assert_called_once()
        judge.generate.reset_mock()
        assert repeated.evaluate(path) == scores
        judge.generate.assert_not_called()


@pytest.mark.parametrize('missing', ['orig_index', 'sample_id', 'prediction'])
def test_incomplete_json_predictions(tmp_path, missing):
    from vlmeval.dataset.utils.repeat import RepeatedDataset
    from vlmeval.smp import dump

    inner = mock.Mock(data=pd.DataFrame({'index': ['q1']}))
    repeated = RepeatedDataset(inner, 2)
    rows = repeated.data.assign(prediction='green')
    path = str(tmp_path / 'predictions.json')
    dump(rows.drop(columns=missing), path)
    with pytest.raises(ValueError, match='Invalid prediction table' if missing == 'prediction' else missing):
        repeated.evaluate(path)
    inner.evaluate.assert_not_called()
    assert not (tmp_path / 'predictions_runs').exists()
