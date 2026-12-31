"""Regression tests for VLM2Bench counting word-to-number parsing."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest


@pytest.fixture
def vlm2bench_utils():
    utils_path = Path(__file__).resolve().parents[1] / 'vlmeval/dataset/utils/vlm2bench.py'
    spec = importlib.util.spec_from_file_location('vlm2bench_utils_under_test', utils_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def vlm2bench_cls(monkeypatch, vlm2bench_utils):
    root = Path(__file__).resolve().parents[1]
    for name in ('vlmeval', 'vlmeval.dataset', 'vlmeval.dataset.utils'):
        package = ModuleType(name)
        package.__path__ = [str(root.joinpath(*name.split('.')))]
        monkeypatch.setitem(sys.modules, name, package)

    monkeypatch.setitem(sys.modules, 'vlmeval.dataset.utils.vlm2bench', vlm2bench_utils)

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
        if path.endswith('.csv'):
            return pd.read_csv(path)
        raise ValueError(f'Unsupported path: {path}')

    def _dump(data, path):
        path = str(path)
        if path.endswith('.csv'):
            data.to_csv(path, index=False)
        elif path.endswith('.xlsx'):
            data.to_excel(path, index=False)
        elif path.endswith('.tsv'):
            data.to_csv(path, sep='\t', index=False)
        else:
            raise ValueError(f'Unsupported path: {path}')

    def _get_intermediate_file_path(eval_file, suffix, target_format=None):
        p = Path(eval_file)
        ext = f'.{target_format}' if target_format else p.suffix
        return str(p.with_name(f'{p.stem}{suffix}{ext}'))

    smp = ModuleType('vlmeval.smp')
    smp.dump = _dump
    smp.load = _load
    smp.toliststr = lambda v: v if isinstance(v, list) else [str(v)]
    smp.get_intermediate_file_path = _get_intermediate_file_path
    monkeypatch.setitem(sys.modules, 'vlmeval.smp', smp)

    smp_file = ModuleType('vlmeval.smp.file')
    smp_file.get_intermediate_file_path = _get_intermediate_file_path
    monkeypatch.setitem(sys.modules, 'vlmeval.smp.file', smp_file)

    spec = importlib.util.spec_from_file_location('vlmeval.dataset.vlm2bench', root / 'vlmeval/dataset/vlm2bench.py')
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset.vlm2bench', mod)
    spec.loader.exec_module(mod)
    return mod.VLM2Bench


@pytest.mark.parametrize('phrase, expected', [
    ('zero', 0),
    ('zero hundred', 0),
    ('zero thousand', 0),
    ('one', 1),
    ('twenty-one', 21),
    ('one hundred and twenty-three', 123),
    ('thousand', 1000),
    ('one thousand', 1000),
    ('two thousand', 2000),
    ('one thousand and five', 1005),
    ('one thousand two hundred', 1200),
    ('two thousand three hundred forty-five', 2345),
    ('one hundred thousand', 100000),
    ('two hundred thousand', 200000),
    ('one hundred twenty thousand', 120000),
    ('two hundred and fifty thousand', 250000),
    ('one hundred and one thousand', 101000),
    ('one hundred and twenty-three thousand four hundred and fifty-six', 123456),
])
def test_words_to_num_parses_zero_and_thousand_phrases(vlm2bench_utils, phrase, expected):
    assert vlm2bench_utils.words_to_num(phrase) == expected


@pytest.mark.parametrize('phrase', [
    '',
    'and',
    'none',
    'unknown',
    'sandwich',
])
def test_words_to_num_rejects_non_number_words(vlm2bench_utils, phrase):
    assert vlm2bench_utils.words_to_num(phrase) is None


@pytest.mark.parametrize('text, expected', [
    ('zero', 0),
    ('There are zero items.', 0),
    ('one thousand', 1000),
    ('one thousand two hundred', 1200),
    ('two thousand and five', 2005),
    ('There are one hundred and twenty thousand items.', 120000),
])
def test_parse_model_answer_handles_zero_and_thousand(vlm2bench_utils, text, expected):
    assert vlm2bench_utils.parse_model_answer(text) == expected


def test_cnt_aggregate_metric_scores_zero_and_thousand_full_credit(vlm2bench_utils):
    results = [
        {
            'answer': 0,
            'prediction': 'zero',
            'image_seq_len': 2
        },
        {
            'answer': 0,
            'prediction': '0',
            'image_seq_len': 2
        },
        {
            'answer': 1000,
            'prediction': 'one thousand',
            'image_seq_len': 1000
        },
        {
            'answer': 1200,
            'prediction': 'one thousand two hundred',
            'image_seq_len': 1200
        },
    ]
    assert vlm2bench_utils.cnt_aggregate_metric(results) == pytest.approx(100.0)


@pytest.mark.parametrize('ext', ['tsv', 'xlsx'])
def test_vlm2bench_evaluate_tsv_and_xlsx(vlm2bench_cls, tmp_path, ext):
    df = pd.DataFrame([
        {
            'index': 'oc-cnt_0',
            'question': 'How many?',
            'answer': 0,
            'category': 'oc-cnt',
            'prediction': 'zero',
            'image_seq_len': 2,
        },
        {
            'index': 'oc-cnt_1',
            'question': 'How many?',
            'answer': 1000,
            'category': 'oc-cnt',
            'prediction': 'one thousand',
            'image_seq_len': 1000,
        },
        {
            'index': 'pc-cnt_0',
            'question': 'How many?',
            'answer': 0,
            'category': 'pc-cnt',
            'prediction': '0',
            'image_seq_len': 2,
        },
        {
            'index': 'pc-cnt_1',
            'question': 'How many?',
            'answer': 1200,
            'category': 'pc-cnt',
            'prediction': 'one thousand two hundred',
            'image_seq_len': 1200,
        },
        {
            'index': 'pc-cnt_2',
            'question': 'How many?',
            'answer': 3,
            'category': 'pc-cnt',
            'prediction': 'two',
            'image_seq_len': 4,
        },
        {
            'index': 'pc-cnt_3',
            'question': 'How many?',
            'answer': 0,
            'category': 'pc-cnt',
            'prediction': 'none',
            'image_seq_len': 2,
        },
    ])
    eval_file = tmp_path / f'pred.{ext}'
    if ext == 'tsv':
        df.to_csv(eval_file, sep='\t', index=False)
    else:
        df.to_excel(eval_file, index=False)

    scores = vlm2bench_cls.evaluate(str(eval_file))
    expected_pc = (100.0 + 100.0 + 100.0 * (1.0 - 0.5**0.1) + 0.0) / 4
    assert scores['oc-cnt'].iloc[0] == pytest.approx(100.0)
    assert scores['pc-cnt'].iloc[0] == pytest.approx(expected_pc)
