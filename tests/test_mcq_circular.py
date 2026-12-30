import sys
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest


@pytest.fixture()
def mcq(monkeypatch, tmp_path):
    # Skip registration of unrelated models and datasets, keeping the real scoring and file helpers.
    existing = set(sys.modules)
    for name in ('vlmeval', 'vlmeval.dataset'):
        package = ModuleType(name)
        package.__path__ = [str(Path(__file__).resolve().parents[1].joinpath(*name.split('.')))]
        monkeypatch.setitem(sys.modules, name, package)

    from vlmeval.dataset.image_mcq import ImageMCQDataset
    from vlmeval.dataset.utils import multiple_choice
    from vlmeval.smp import dump, load, load_prediction_file

    def local_path(path):
        path = Path(path)
        if path.parent == Path('/tmp'):
            return str(tmp_path / path.name)
        return str(path)

    monkeypatch.setattr(multiple_choice, 'dump', lambda data, path: dump(data, local_path(path)))
    monkeypatch.setattr(multiple_choice, 'load', lambda path: load(local_path(path)))

    yield object.__new__(ImageMCQDataset), load_prediction_file

    for name in sys.modules.keys() - existing:
        if name.startswith('vlmeval.'):
            sys.modules.pop(name)


@pytest.mark.parametrize('fmt', ['json', 'tsv'])
@pytest.mark.parametrize('has_group_index', [False, True])
def test_circular_evaluation_loads_predictions_and_selects_circ0(mcq, tmp_path, monkeypatch, fmt, has_group_index):
    dataset, load_predictions = mcq
    dataset.dataset_name = 'CCBench'
    # The second question is correct only on the first ordering of its choices.
    dataset.data = pd.DataFrame({
        'index': [0, 10, 1000000, 1000010],
        'question': ['first', 'second', 'first', 'second'],
        'answer': ['A', 'B', 'B', 'A'],
        'A': ['red', 'red', 'blue', 'blue'],
        'B': ['blue', 'blue', 'red', 'red'],
    })
    if has_group_index:
        dataset.data.loc[2, 'index'] = 20
    predictions = dataset.data.assign(prediction=['A', 'B', 'B', 'B'])
    predictions['index'] = predictions['index'].astype(str)
    if has_group_index:
        predictions['g_index'] = ['0', '10', '0', '10']
    predictions = predictions.iloc[::-1]
    path = tmp_path / f'predictions.{fmt}'
    if fmt == 'json':
        predictions.to_json(path, orient='records')
    else:
        predictions.to_csv(path, sep='\t', index=False)
    monkeypatch.setenv('PRED_FORMAT', fmt)
    monkeypatch.setenv('PRINT_VANILLA', '1')

    scores = dataset.evaluate(str(path), model='exact_matching', nproc=1)
    rows = load_predictions(str(tmp_path / f'predictions_exact_matching_result.{fmt}'))

    assert scores['Overall'].tolist() == [0.5]
    assert rows['index'].tolist() == [0, 10]
    assert rows['question'].tolist() == ['first', 'second']
    assert rows['hit'].tolist() == [1, 0]
    first = load_predictions(str(tmp_path / f'predictions_exact_matching_vanilla_circ0_result.{fmt}'))
    assert sorted(first['index']) == [0, 10]
