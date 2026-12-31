"""Regression tests for the NPMM Hamiltonian cycle validator."""

import importlib.util
import json
import runpy
import sys
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest


@pytest.fixture
def validate():
    validator = Path(__file__).resolve().parents[1] / 'vlmeval/dataset/utils/NPMM/hamiltonian_cycle.py'
    return runpy.run_path(str(validator))['validation']


@pytest.fixture
def npmm_cls(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    for name in ('vlmeval', 'vlmeval.dataset', 'vlmeval.dataset.utils', 'vlmeval.dataset.utils.NPMM'):
        package = ModuleType(name)
        package.__path__ = [str(root.joinpath(*name.split('.')))]
        monkeypatch.setitem(sys.modules, name, package)

    class _ImageBaseDataset:
        pass

    img_base = ModuleType('vlmeval.dataset.image_base')
    img_base.ImageBaseDataset = _ImageBaseDataset
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset.image_base', img_base)

    def _load(path):
        path = str(path)
        if path.endswith('.xlsx'):
            return pd.read_excel(path)
        if path.endswith('.tsv'):
            return pd.read_csv(path, sep='\t')
        if path.endswith('.json'):
            return json.loads(Path(path).read_text(encoding='utf-8'))
        raise ValueError(f'Unsupported path: {path}')

    def _dump(data, path):
        path = str(path)
        if path.endswith('.json'):
            Path(path).write_text(json.dumps(data), encoding='utf-8')
        elif path.endswith('.xlsx'):
            data.to_excel(path, index=False)
        elif path.endswith('.tsv'):
            data.to_csv(path, sep='\t', index=False)
        elif path.endswith('.csv'):
            data.to_csv(path, index=False)
        else:
            raise ValueError(f'Unsupported path: {path}')

    def _get_intermediate_file_path(eval_file, suffix, target_format=None):
        p = Path(eval_file)
        ext = f'.{target_format}' if target_format else p.suffix
        return str(p.with_name(f'{p.stem}{suffix}{ext}'))

    smp = ModuleType('vlmeval.smp')
    smp.dump = _dump
    smp.load = _load
    smp.get_intermediate_file_path = _get_intermediate_file_path
    monkeypatch.setitem(sys.modules, 'vlmeval.smp', smp)

    for task_mod in (
            'dominating_set',
            'feedback_vertex',
            'gcp',
            'maximum_cut',
            'maximum_set',
            'mcp',
            'minimum_cut',
            'tsp',
            'vertex_cover',
    ):
        stub = ModuleType(f'vlmeval.dataset.utils.NPMM.{task_mod}')
        stub.validation = lambda *a, **k: (True, -1, 'stub')
        monkeypatch.setitem(sys.modules, f'vlmeval.dataset.utils.NPMM.{task_mod}', stub)

    spec = importlib.util.spec_from_file_location('vlmeval.dataset.NPMM', root / 'vlmeval/dataset/NPMM.py')
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset.NPMM', mod)
    spec.loader.exec_module(mod)
    return mod.NPMM


CYCLE4 = {'0': [1, 3], '1': [0, 2], '2': [1, 3], '3': [2, 0]}
PATH3 = {'0': [1], '1': [0, 2], '2': [1]}
STAR4 = {'0': [1, 2, 3], '1': [0], '2': [0], '3': [0]}
DISCONNECTED4 = {'0': [1], '1': [0], '2': [3], '3': [2]}
ISOLATED4 = {'0': [1, 2], '1': [0, 2], '2': [0, 1], '3': []}


@pytest.mark.parametrize('graph, answer, expected_len', [
    (CYCLE4, 'Answer: [0, 1, 2, 3, 0]', 5),
    (CYCLE4, 'Answer: 0 -> 1 -> 2 -> 3 -> 0', 5),
    (CYCLE4, 'Answer: [2, 3, 0, 1, 2]', 5),
    ({
        '0': [1],
        '1': [0]
    }, 'Answer: [0, 1, 0]', 3),
    ({
        '0': [0]
    }, 'Answer: [0, 0]', 2),
])
def test_accepts_valid_hamiltonian_cycles(validate, graph, answer, expected_len):
    is_invalid, length, _ = validate(graph, answer)
    assert not is_invalid
    assert length == expected_len


@pytest.mark.parametrize('graph, answer', [
    (PATH3, 'Answer: [0, 1, 0]'),
    (STAR4, 'Answer: [0, 2, 0]'),
    (DISCONNECTED4, 'Answer: [0, 1, 0]'),
    (ISOLATED4, 'Answer: [0, 1, 2, 0]'),
    (CYCLE4, 'Answer: [0, 1, 0]'),
    (CYCLE4, 'Answer: [0, 1, 2, 0]'),
    ({}, 'Answer: [0]'),
    ({
        '0': []
    }, 'Answer: [0]'),
    ({
        '0': []
    }, 'Answer: [0, 0]'),
    ({
        '0': [0]
    }, 'Answer: [0]'),
    ({
        '0': [0, 1],
        '1': [0]
    }, 'Answer: [0, 0]'),
    ({
        '0': [1, 2],
        '1': [0]
    }, 'Answer: [0, 1, 0]'),
])
def test_rejects_incomplete_closed_walks(validate, graph, answer):
    is_invalid, penalty, _ = validate(graph, answer)
    assert is_invalid
    assert penalty == -1


def test_rejects_extra_unknown_nodes_with_accurate_message(validate):
    is_invalid, penalty, msg = validate(CYCLE4, 'Answer: [0, 1, 2, 3, 99, 0]')
    assert is_invalid
    assert penalty == -1
    assert "extra ['99']" in msg


@pytest.mark.parametrize('answer', [
    'Answer: [0, 1, 2, 3]',
    'Answer: [0, 1, 2, 1, 0]',
    'Answer: [0, 1, 3, 2, 0]',
    'Answer: []',
    '[0, 1, 2, 3, 0]',
])
def test_rejects_other_invalid_cycles(validate, answer):
    is_invalid, penalty, _ = validate(CYCLE4, answer)
    assert is_invalid
    assert penalty == -1


@pytest.mark.parametrize('ext', ['tsv', 'xlsx'])
def test_npmm_evaluate_scores_partial_walks_as_invalid(npmm_cls, tmp_path, ext):
    df = pd.DataFrame([
        {
            'index': 0,
            'data_source': 'npmm/NpHamiltonianCycle',
            'graph': str(CYCLE4),
            'ground_truth': 5,
            'prediction': 'Answer: [0, 1, 2, 3, 0]',
        },
        {
            'index': 1,
            'data_source': 'npmm/NpHamiltonianCycle',
            'graph': str(STAR4),
            'ground_truth': 5,
            'prediction': 'Answer: [0, 2, 0]',
        },
    ])
    eval_file = tmp_path / f'pred.{ext}'
    if ext == 'tsv':
        df.to_csv(eval_file, sep='\t', index=False)
    else:
        df.to_excel(eval_file, index=False)

    evaluator = npmm_cls.__new__(npmm_cls)
    evaluator.evaluate(str(eval_file))
    stats_file = tmp_path / 'pred_subtask_stats.json'
    stats = json.loads(stats_file.read_text(encoding='utf-8'))
    assert stats['NpHamiltonianCycle']['SR'] == pytest.approx(0.5)
    assert stats['NpHamiltonianCycle']['AR'] == pytest.approx(0.5)
