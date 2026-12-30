"""Regression tests for OCRMetaReasoning metric aggregation."""

import importlib.util
import json
import math
import sys
import types
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture()
def ocr_meta_reasoning_cls(monkeypatch, tmp_path):
    """Load vlmeval/dataset/ocr_meta_reasoning.py with minimal package stubs."""
    repo = Path(__file__).resolve().parents[1]

    vlmeval_pkg = types.ModuleType('vlmeval')
    vlmeval_pkg.__path__ = [str(repo / 'vlmeval')]
    monkeypatch.setitem(sys.modules, 'vlmeval', vlmeval_pkg)

    smp_mod = types.ModuleType('vlmeval.smp')
    smp_mod.INFER_FAIL_MSG = 'Failed to obtain answer via API.'
    smp_mod.LMUDataRoot = lambda: str(tmp_path)
    smp_mod.download_file = lambda *a, **k: None
    smp_mod.md5 = lambda *a, **k: ''
    smp_mod.load = lambda path: (pd.read_excel(path) if str(path).endswith('.xlsx') else pd.read_csv(path, sep='\t'))

    def _dump(data, path):
        if str(path).endswith('.json'):
            Path(path).write_text(json.dumps(data, indent=2), encoding='utf-8')
        elif isinstance(data, pd.DataFrame):
            data.to_excel(path, index=False)

    def _get_intermediate(eval_file, suffix, target_format=None):
        p = Path(eval_file)
        ext = f'.{target_format}' if target_format else p.suffix
        return str(p.with_name(f'{p.stem}{suffix}{ext}'))

    smp_mod.dump = _dump
    smp_mod.get_intermediate_file_path = _get_intermediate
    monkeypatch.setitem(sys.modules, 'vlmeval.smp', smp_mod)

    utils_mod = types.ModuleType('vlmeval.utils')
    utils_mod.track_progress_rich = lambda *a, **k: []
    monkeypatch.setitem(sys.modules, 'vlmeval.utils', utils_mod)

    ds_pkg = types.ModuleType('vlmeval.dataset')
    ds_pkg.__path__ = [str(repo / 'vlmeval/dataset')]
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset', ds_pkg)

    img_base = types.ModuleType('vlmeval.dataset.image_base')

    class ImageBaseDataset:
        pass

    img_base.ImageBaseDataset = ImageBaseDataset
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset.image_base', img_base)

    ds_utils = types.ModuleType('vlmeval.dataset.utils')
    ds_utils.__path__ = [str(repo / 'vlmeval/dataset/utils')]
    ds_utils.build_judge = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset.utils', ds_utils)

    ans_spec = importlib.util.spec_from_file_location(
        'vlmeval.dataset.utils.ocr_meta_reasoning_answer',
        repo / 'vlmeval/dataset/utils/ocr_meta_reasoning_answer.py',
    )
    ans_mod = importlib.util.module_from_spec(ans_spec)
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset.utils.ocr_meta_reasoning_answer', ans_mod)
    ans_spec.loader.exec_module(ans_mod)

    mod_spec = importlib.util.spec_from_file_location(
        'vlmeval.dataset.ocr_meta_reasoning',
        repo / 'vlmeval/dataset/ocr_meta_reasoning.py',
    )
    mod = importlib.util.module_from_spec(mod_spec)
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset.ocr_meta_reasoning', mod)
    mod_spec.loader.exec_module(mod)
    return mod.OCRMetaReasoning


def _make_row(index, prediction, answer, answer_type, metric, ability='meta_deductive'):
    return {
        'index': index,
        'prediction': prediction,
        'answer': answer,
        'meta_reasoning_type': ability,
        'reasoning_taxonomy': 'rule_following',
        'answer_type': answer_type,
        'metric': metric,
    }


def test_numeric_answer_type_score_aggregates_float_and_integer(ocr_meta_reasoning_cls, tmp_path):
    """Both float and integer samples must contribute sample-weighted to numeric score."""
    dataset = ocr_meta_reasoning_cls.__new__(ocr_meta_reasoning_cls)
    dataset.dataset_name = 'OCR-MetaReasoning'

    # 1 wrong float (0.0) + 3 correct integers (1.0) => true numeric mean = 0.75
    rows = [
        _make_row(0, 'Final Answer: 9.99', '3.14', 'float', 'numeric_tol', 'meta_deductive'),
        _make_row(1, 'Final Answer: 42', '42', 'integer', 'exact', 'meta_deductive'),
        _make_row(2, 'Final Answer: 7', '7', 'integer', 'exact', 'meta_inductive'),
        _make_row(3, 'Final Answer: 100', '100', 'integer', 'exact', 'meta_abductive'),
        _make_row(4, 'Final Answer: ok', 'ok', 'string', 'exact', 'meta_abductive'),
    ]
    eval_file = tmp_path / 'mixed.xlsx'
    pd.DataFrame(rows).to_excel(eval_file, index=False)

    result = dataset.evaluate(str(eval_file))
    assert math.isclose(result['answer_type_detail_score']['float'], 0.0, abs_tol=1e-9)
    assert math.isclose(result['answer_type_detail_score']['integer'], 1.0, abs_tol=1e-9)
    assert math.isclose(result['answer_type_score']['numeric'], 0.75, abs_tol=1e-9)
    assert math.isclose(result['answer_type_score']['string'], 1.0, abs_tol=1e-9)


def test_numeric_answer_type_score_float_only_and_empty_successful(ocr_meta_reasoning_cls, tmp_path):
    """Handles float-only splits and all-failed (empty successful) DataFrames cleanly."""
    dataset = ocr_meta_reasoning_cls.__new__(ocr_meta_reasoning_cls)
    dataset.dataset_name = 'OCR-MetaReasoning'

    float_only = [
        _make_row(0, 'Final Answer: 3.14', '3.14', 'float', 'numeric_tol'),
        _make_row(1, 'Final Answer: 9.99', '2.71', 'float', 'numeric_tol'),
    ]
    f1 = tmp_path / 'float_only.xlsx'
    pd.DataFrame(float_only).to_excel(f1, index=False)
    res1 = dataset.evaluate(str(f1))
    assert math.isclose(res1['answer_type_score']['numeric'], 0.5, abs_tol=1e-9)

    all_failed = [
        _make_row(0, 'Failed to obtain answer via API.', '3.14', 'float', 'numeric_tol'),
        _make_row(1, 'Failed to obtain answer via API.', '42', 'integer', 'exact'),
    ]
    f2 = tmp_path / 'all_failed.xlsx'
    pd.DataFrame(all_failed).to_excel(f2, index=False)
    res2 = dataset.evaluate(str(f2))
    assert res2['answer_type_score'] == {}
    assert res2['answer_type_detail_score'] == {}
