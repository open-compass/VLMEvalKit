"""Regression tests for V2PBench evaluation and scoring utilities."""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest


@pytest.fixture
def v2pbench_cls(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    for name in ('vlmeval', 'vlmeval.dataset', 'vlmeval.dataset.utils', 'vlmeval.dataset.utils.v2pbench'):
        package = ModuleType(name)
        package.__path__ = [str(root.joinpath(*name.split('.')))]
        monkeypatch.setitem(sys.modules, name, package)

    class _VideoBaseDataset:
        pass

    video_base = ModuleType('vlmeval.dataset.video_base')
    video_base.VideoBaseDataset = _VideoBaseDataset
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset.video_base', video_base)

    def _load(path):
        path = str(path)
        if path.endswith('.xlsx'):
            return pd.read_excel(path)
        if path.endswith('.tsv'):
            return pd.read_csv(path, sep='\t')
        if path.endswith('.csv'):
            return pd.read_csv(path)
        if path.endswith('.json'):
            return json.loads(Path(path).read_text(encoding='utf-8'))
        if path.endswith('.pkl'):
            return {}
        raise ValueError(f'Unsupported path: {path}')

    def _dump(data, path):
        path = str(path)
        if path.endswith('.xlsx'):
            data.to_excel(path, index=False)
        elif path.endswith('.tsv'):
            data.to_csv(path, sep='\t', index=False)
        elif path.endswith('.csv'):
            data.to_csv(path, index=False)
        elif path.endswith('.json'):
            Path(path).write_text(json.dumps(data), encoding='utf-8')
        else:
            raise ValueError(f'Unsupported path: {path}')

    def _get_intermediate_file_path(eval_file, suffix, target_format=None):
        p = Path(eval_file)
        ext = f'.{target_format}' if target_format else p.suffix
        return str(p.with_name(f'{p.stem}{suffix}{ext}'))

    smp = ModuleType('vlmeval.smp')
    smp.dump = _dump
    smp.load = _load
    smp.extract_json_objects = lambda s: []
    smp.get_cache_path = lambda *a, **k: None
    smp.get_intermediate_file_path = _get_intermediate_file_path
    smp.modelscope_flag_set = lambda: False
    monkeypatch.setitem(sys.modules, 'vlmeval.smp', smp)

    cau_spec = importlib.util.spec_from_file_location('vlmeval.dataset.utils.v2pbench.cau_acc',
                                                      root / 'vlmeval/dataset/utils/v2pbench/cau_acc.py')
    cau_mod = importlib.util.module_from_spec(cau_spec)
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset.utils.v2pbench.cau_acc', cau_mod)
    cau_spec.loader.exec_module(cau_mod)

    spec = importlib.util.spec_from_file_location('vlmeval.dataset.v2pbench', root / 'vlmeval/dataset/v2pbench.py')
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset.v2pbench', mod)
    spec.loader.exec_module(mod)
    return mod.V2PBench, cau_mod


def _write_df(df, path, ext):
    if ext == 'tsv':
        df.to_csv(path, sep='\t', index=False)
    else:
        df.to_excel(path, index=False)


@pytest.mark.parametrize('ext', ['tsv', 'xlsx'])
@pytest.mark.parametrize('indices', [
    [0, 1],
    [1, 0],
    [1, 2],
    [10, 20],
    ['vid_1', 'vid_2'],
])
def test_v2pbench_evaluate_aligns_scores_by_row_not_index_label(v2pbench_cls, tmp_path, ext, indices):
    cls, _ = v2pbench_cls
    df = pd.DataFrame([
        {
            'index': indices[0],
            'dimension': 1,
            'duration': 120,
            'answer': 'A',
            'prediction': '<think>maybe B</think>Answer: A',
        },
        {
            'index': indices[1],
            'dimension': 2,
            'duration': 600,
            'answer': 'B',
            'prediction': 'C',
        },
    ])
    eval_file = tmp_path / f'pred.{ext}'
    _write_df(df, eval_file, ext)

    cls.evaluate(str(eval_file))

    score_xlsx = tmp_path / 'pred_score.xlsx'
    scored = pd.read_excel(score_xlsx)
    assert len(scored) == 2
    assert scored['score'].tolist() == [1, 0]

    summary_txt = (tmp_path / 'pred_score.txt').read_text(encoding='utf-8')
    assert 'OA: 1.000' in summary_txt
    assert 'HA: 0.000' in summary_txt
    assert 'Total Correct: 1' in summary_txt
    assert 'Total Success: 2' in summary_txt
    assert 'Accuracy:      0.500' in summary_txt


@pytest.mark.parametrize('ext', ['tsv', 'xlsx'])
def test_v2pbench_evaluate_handles_duplicate_indices_independently(v2pbench_cls, tmp_path, ext):
    cls, _ = v2pbench_cls
    df = pd.DataFrame([
        {
            'index': 7,
            'dimension': 1,
            'duration': 100,
            'answer': 'A',
            'prediction': 'B',
        },
        {
            'index': 7,
            'dimension': 1,
            'duration': 100,
            'answer': 'B',
            'prediction': 'B',
        },
    ])
    eval_file = tmp_path / f'dup.{ext}'
    _write_df(df, eval_file, ext)

    cls.evaluate(str(eval_file))

    scored = pd.read_excel(tmp_path / 'dup_score.xlsx')
    assert scored['score'].tolist() == [0, 1]


@pytest.mark.parametrize('ext', ['tsv', 'xlsx'])
def test_v2pbench_evaluate_handles_empty_predictions(v2pbench_cls, tmp_path, ext):
    cls, _ = v2pbench_cls
    df = pd.DataFrame(columns=['index', 'dimension', 'duration', 'answer', 'prediction'])
    eval_file = tmp_path / f'empty.{ext}'
    _write_df(df, eval_file, ext)

    cls.evaluate(str(eval_file))

    summary_txt = (tmp_path / 'empty_score.txt').read_text(encoding='utf-8')
    assert 'Total Correct: 0' in summary_txt
    assert 'Total Success: 0' in summary_txt
    assert 'Accuracy:      0.000' in summary_txt


@pytest.mark.parametrize('ext', ['xlsx', 'tsv', 'csv', 'json'])
def test_xlsx2json_supports_tabular_formats(v2pbench_cls, tmp_path, ext):
    _, cau_mod = v2pbench_cls
    df = pd.DataFrame([{'index': 1, 'score': 1}])
    src = tmp_path / f'scores.{ext}'
    dst = tmp_path / 'scores.json'
    if ext == 'xlsx':
        df.to_excel(src, index=False)
    elif ext == 'tsv':
        df.to_csv(src, sep='\t', index=False)
    elif ext == 'csv':
        df.to_csv(src, index=False)
    else:
        src.write_text(df.to_json(orient='records'), encoding='utf-8')

    cau_mod.xlsx2json(str(src), str(dst))
    records = json.loads(dst.read_text(encoding='utf-8'))
    assert records == [{'index': 1, 'score': 1}]
