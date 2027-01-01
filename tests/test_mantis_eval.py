"""Unit tests for MantisEval interleaved prompt construction and deterministic scoring."""

import importlib.util
import json
import math
import sys
import types
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture()
def mantis_mod(monkeypatch, tmp_path):
    """Load vlmeval/dataset/mantis_eval.py with minimal package stubs."""
    repo = Path(__file__).resolve().parents[1]

    vlmeval_pkg = types.ModuleType('vlmeval')
    vlmeval_pkg.__path__ = [str(repo / 'vlmeval')]
    monkeypatch.setitem(sys.modules, 'vlmeval', vlmeval_pkg)

    smp_mod = types.ModuleType('vlmeval.smp')
    smp_mod.LMUDataRoot = lambda: str(tmp_path)
    smp_mod.toliststr = lambda x: list(x) if isinstance(x, (list, tuple)) else [x]
    smp_mod.load = lambda path: (pd.read_excel(path) if str(path).endswith('.xlsx') else pd.read_csv(path, sep='\t'))

    def _dump(data, path):
        p = Path(path)
        if p.suffix == '.csv':
            data.to_csv(p, index=False)
        elif p.suffix == '.tsv':
            data.to_csv(p, sep='\t', index=False)
        else:
            data.to_excel(p, index=False)

    def _get_intermediate(eval_file, suffix, target_format=None):
        p = Path(eval_file)
        ext = f'.{target_format}' if target_format else p.suffix
        return str(p.with_name(f'{p.stem}{suffix}{ext}'))

    smp_mod.dump = _dump
    smp_mod.get_intermediate_file_path = _get_intermediate
    monkeypatch.setitem(sys.modules, 'vlmeval.smp', smp_mod)

    status_mod = types.ModuleType('vlmeval.smp.status_report')
    status_mod.is_number = lambda x: isinstance(x, (int, float)) and not math.isnan(x)
    status_mod.flatten_summary_metrics = lambda df: {
        f'Category={row["Category"]}|Accuracy': row['Accuracy']
        for _, row in df.iterrows()
    }
    monkeypatch.setitem(sys.modules, 'vlmeval.smp.status_report', status_mod)

    ds_pkg = types.ModuleType('vlmeval.dataset')
    ds_pkg.__path__ = [str(repo / 'vlmeval/dataset')]
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset', ds_pkg)

    img_base = types.ModuleType('vlmeval.dataset.image_base')

    class ImageBaseDataset:

        @classmethod
        def report_primary_metric(cls, metrics):
            return {}

    img_base.ImageBaseDataset = ImageBaseDataset
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset.image_base', img_base)

    spec = importlib.util.spec_from_file_location(
        'vlmeval.dataset.mantis_eval',
        repo / 'vlmeval/dataset/mantis_eval.py',
    )
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset.mantis_eval', mod)
    spec.loader.exec_module(mod)
    return mod


def test_prompt_and_interleaving(mantis_mod):
    mc = mantis_mod.format_mantis_question(
        'Compare <image> and <image>.',
        'multi-choice',
        ['(A) First', 'Second'],
    )
    assert '\n (A) First' in mc
    assert '\n (B) Second' in mc
    assert mc.endswith("Answer with the option's letter from the given choices directly.")

    msgs = mantis_mod.interleave_prompt(mc, ['a.png', 'b.png'])
    types_seq = [m['type'] for m in msgs]
    assert types_seq == ['text', 'image', 'text', 'image', 'text']
    assert [m['value'] for m in msgs if m['type'] == 'image'] == ['a.png', 'b.png']

    # Fewer <image> placeholders than images => prepends missing images
    msgs_prepend = mantis_mod.interleave_prompt('Which zebra has one leg?', ['1.png', '2.png'])
    assert [m['type'] for m in msgs_prepend] == ['image', 'image', 'text']

    # More <image> placeholders than images (e.g. wc_53) => uses all available images safely
    msgs_extra = mantis_mod.interleave_prompt(
        '<image> <image> <image> <image> Which image?',
        ['1.png', '2.png', '3.png'],
    )
    assert [m['value'] for m in msgs_extra if m['type'] == 'image'] == ['1.png', '2.png', '3.png']


def test_get_prediction_parity(mantis_mod):
    opts = ['(A) Red bus', '(B) Blue bus', '(C) Both']
    gp = mantis_mod.get_prediction

    assert gp('multi-choice', 'C', 'C', opts)['correct']
    assert gp('multi-choice', 'The answer is (C)', 'C', opts)['correct']
    assert gp('multi-choice', 'Final Answer: C', 'C', opts)['correct']
    assert not gp('multi-choice', 'A', 'C', opts)['correct']
    assert gp('multi-choice', 'Red bus', 'A', opts)['correct']

    assert gp('short-answer', 'Analysis... Final Answer: Motion', 'motion', [])['correct']
    assert gp('short-answer', 'yes', 'Yes', [])['correct']
    assert not gp('short-answer', 'Final Answer: static', 'motion', [])['correct']
    assert not gp('short-answer', float('nan'), 'motion', [])['correct']


def test_evaluate_overall_and_types(mantis_mod, tmp_path):
    ds = mantis_mod.MantisEval.__new__(mantis_mod.MantisEval)
    ds.dataset_name = 'MantisEval'
    ds.data = pd.DataFrame([
        {
            'index': 'mc_1',
            'question_type': 'multi-choice',
            'category': 'Common Sense',
            'options': json.dumps(['(A) Yes', '(B) No']),
            'answer': 'A',
        },
        {
            'index': 'mc_2',
            'question_type': 'multi-choice',
            'category': 'Common Sense',
            'options': json.dumps(['(A) Left', '(B) Right']),
            'answer': 'B',
        },
        {
            'index': 'sa_1',
            'question_type': 'short-answer',
            'category': 'Counting',
            'options': json.dumps([]),
            'answer': '4',
        },
    ])

    pred_file = tmp_path / 'preds.tsv'
    pd.DataFrame([
        {
            'index': 'mc_1',
            'prediction': 'A'
        },
        {
            'index': 'mc_2',
            'prediction': 'A'
        },
        {
            'index': 'sa_1',
            'prediction': 'Final Answer: 4'
        },
    ]).to_csv(pred_file, sep='\t', index=False)

    res = ds.evaluate(str(pred_file))
    by_cat = res.set_index('Category')['Accuracy'].to_dict()
    assert math.isclose(by_cat['Overall'], 200.0 / 3.0, abs_tol=1e-9)
    assert math.isclose(by_cat['multi-choice'], 50.0, abs_tol=1e-9)
    assert math.isclose(by_cat['short-answer'], 100.0, abs_tol=1e-9)
    assert math.isclose(
        ds.report_primary_metric(res)['Category=Overall|Accuracy'],
        200.0 / 3.0,
        abs_tol=1e-9,
    )
