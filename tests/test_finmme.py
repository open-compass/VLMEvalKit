"""Unit tests for FinMME prompt construction and deterministic scoring."""

import importlib.util
import math
import sys
import types
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture()
def finmme_mod(monkeypatch, tmp_path):
    """Load vlmeval/dataset/finmme.py with minimal package stubs."""
    repo = Path(__file__).resolve().parents[1]

    vlmeval_pkg = types.ModuleType('vlmeval')
    vlmeval_pkg.__path__ = [str(repo / 'vlmeval')]
    monkeypatch.setitem(sys.modules, 'vlmeval', vlmeval_pkg)

    smp_mod = types.ModuleType('vlmeval.smp')
    smp_mod.LMUDataRoot = lambda: str(tmp_path)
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
        'vlmeval.dataset.finmme',
        repo / 'vlmeval/dataset/finmme.py',
    )
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset.finmme', mod)
    spec.loader.exec_module(mod)
    return mod


def test_prompt_parity_across_question_types(finmme_mod):
    sc = finmme_mod.build_finmme_prompt(
        question='Which quarter grew?',
        question_type='single_choice',
        options='A: Q1\nB: Q2',
        verified_caption='Fig 1',
        related_sentences='Q1 rose.',
    )
    assert 'single choice question' in sc
    assert 'Question: Which quarter grew?' in sc
    assert 'Options: A: Q1\nB: Q2' in sc

    mc = finmme_mod.build_finmme_prompt(
        question='Select all positive years.',
        question_type='multiple_choice',
        options='A: 2021\nB: 2022',
        verified_caption='Fig 2',
        related_sentences='Both grew.',
    )
    assert "split by ','" in mc
    assert 'Options: A: 2021\nB: 2022' in mc

    num = finmme_mod.build_finmme_prompt(
        question='What is the margin?',
        question_type='numerical',
        unit='percentage',
        verified_caption='Fig 3',
        related_sentences='Margin was 12%.',
    )
    assert 'The unit of the answer is percentage.' in num
    assert 'Options:' not in num


def test_check_answer_matches_official_rules(finmme_mod):
    # Single choice
    assert finmme_mod.check_answer('single_choice', 'B', 'Reasoning...\nAnswer: **B**')[0]
    assert finmme_mod.check_answer('single_choice', 'A', 'answer: $\\boxed{A}$')[0]
    assert not finmme_mod.check_answer('single_choice', 'A', 'Answer: C')[0]
    assert not finmme_mod.check_answer('single_choice', 'A', 'No marker here')[0]

    # Multiple choice (order-insensitive set match)
    assert finmme_mod.check_answer('multiple_choice', 'ACD', 'Answer: D,A,C')[0]
    assert not finmme_mod.check_answer('multiple_choice', 'ACD', 'Answer: A,C')[0]

    # Numerical with tolerance & NaN tolerance guard
    assert finmme_mod.check_answer('numerical', '10.0', 'Answer: 10.4', tolerance=0.5)[0]
    assert not finmme_mod.check_answer('numerical', '10.0', 'Answer: 10.6', tolerance=0.5)[0]
    assert finmme_mod.check_answer('numerical', '4', 'Answer: 4', tolerance=float('nan'))[0]
    assert not finmme_mod.check_answer('numerical', '4', 'Answer: N/A', tolerance=0.5)[0]


def test_evaluate_oracle_and_partial(finmme_mod, tmp_path):
    ds = finmme_mod.FinMME.__new__(finmme_mod.FinMME)
    ds.dataset_name = 'FinMME'
    ds.data = pd.DataFrame([
        {
            'index': 0,
            'question_type': 'single_choice',
            'answer': 'A',
            'tolerance': 0.0
        },
        {
            'index': 1,
            'question_type': 'multiple_choice',
            'answer': 'AB',
            'tolerance': 0.0
        },
        {
            'index': 2,
            'question_type': 'multiple_choice',
            'answer': 'CD',
            'tolerance': 0.0
        },
        {
            'index': 3,
            'question_type': 'numerical',
            'answer': '25.0',
            'tolerance': 1.0
        },
    ])

    oracle_file = tmp_path / 'oracle.tsv'
    pd.DataFrame([
        {
            'index': 0,
            'prediction': 'Answer: A'
        },
        {
            'index': 1,
            'prediction': 'Answer: B,A'
        },
        {
            'index': 2,
            'prediction': 'Answer: C,D'
        },
        {
            'index': 3,
            'prediction': 'Answer: 25.5'
        },
    ]).to_csv(oracle_file, sep='\t', index=False)

    res = ds.evaluate(str(oracle_file))
    overall = res[res['Category'] == 'Overall'].iloc[0]
    assert math.isclose(overall['Accuracy'], 100.0, abs_tol=1e-9)
    assert math.isclose(overall['Hallucination Rate'], 0.0, abs_tol=1e-9)
    assert math.isclose(overall['Adjusted Score'], 100.0, abs_tol=1e-9)
    assert ds.report_primary_metric(res) == {'Category=Overall|Accuracy': 100.0}

    mixed_file = tmp_path / 'mixed.tsv'
    pd.DataFrame([
        {
            'index': 0,
            'prediction': 'Answer: A'
        },
        {
            'index': 1,
            'prediction': 'Answer: A,B'
        },
        {
            'index': 2,
            'prediction': 'Answer: C'
        },
        {
            'index': 3,
            'prediction': 'Answer: 99'
        },
    ]).to_csv(mixed_file, sep='\t', index=False)

    res_mix = ds.evaluate(str(mixed_file))
    ov = res_mix[res_mix['Category'] == 'Overall'].iloc[0]
    assert math.isclose(ov['Accuracy'], 50.0, abs_tol=1e-9)
    assert math.isclose(ov['Hallucination Rate'], 50.0, abs_tol=1e-9)
    assert math.isclose(ov['Adjusted Score'], 25.0, abs_tol=1e-9)
