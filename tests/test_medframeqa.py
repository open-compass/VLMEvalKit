"""Unit tests for MedFrameQA prompt construction and deterministic MCQ parsing."""

import importlib.util
import json
import math
import sys
import types
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture()
def medframeqa_mod(monkeypatch, tmp_path):
    """Load vlmeval/dataset/medframeqa.py with minimal package stubs."""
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
        'vlmeval.dataset.medframeqa',
        repo / 'vlmeval/dataset/medframeqa.py',
    )
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset.medframeqa', mod)
    spec.loader.exec_module(mod)
    return mod


def test_prompt_formatting(medframeqa_mod):
    prompt = medframeqa_mod.build_medframeqa_prompt(
        'Which pathology is visible across both MRI slices?',
        ['Normal parenchyma', 'Glioblastoma', 'Subdural hematoma'],
    )
    assert prompt.startswith('Question:Which pathology is visible across both MRI slices?')
    assert 'A. Normal parenchyma\nB. Glioblastoma\nC. Subdural hematoma' in prompt


def test_parse_multi_choice_response_variants(medframeqa_mod):
    choices = ['A', 'B', 'C', 'D', 'E', 'F']
    index2ans = {
        'A': 'Normal finding',
        'B': 'Pulmonary embolism',
        'C': 'Pneumothorax',
        'D': 'Pleural effusion',
        'E': 'Atelectasis',
        'F': 'Pneumonia',
    }
    parse = medframeqa_mod.parse_multi_choice_response
    assert parse('Step by step...\nAnswer: C', choices, index2ans) == 'C'
    assert parse('Final Answer: **E**', choices, index2ans) == 'E'
    assert parse('The answer is $\\boxed{F}$.', choices, index2ans) == 'F'
    assert parse('Answer: Based on the scan, C is correct', choices, index2ans) == 'C'
    assert parse('Comparing (A) and (D), the right choice is (D).', choices, index2ans) == 'D'
    assert parse('We see B. followed by C. as the clear finding.', choices, index2ans) == 'C'
    assert parse(
        'Across all frames the filling defect clearly indicates pulmonary embolism in the vessel.',
        choices,
        index2ans,
    ) == 'B'
    assert parse('A', choices, index2ans) == 'A'
    assert parse('', choices, index2ans) == ''
    assert parse(float('nan'), choices, index2ans) == ''


def test_evaluate_breakdowns(medframeqa_mod, tmp_path):
    ds = medframeqa_mod.MedFrameQA.__new__(medframeqa_mod.MedFrameQA)
    ds.dataset_name = 'MedFrameQA'
    opts = json.dumps(['Opt 1', 'Opt 2', 'Opt 3', 'Opt 4'])
    ds.data = pd.DataFrame([
        {
            'index': 'q1',
            'options': opts,
            'answer': 'A',
            'system': 'central_nervous_system',
            'organ': 'brain',
            'modality': 'CT',
            'num_frames': 2,
        },
        {
            'index': 'q2',
            'options': opts,
            'answer': 'B',
            'system': 'respiratory_system',
            'organ': 'lung',
            'modality': 'MRI',
            'num_frames': 3,
        },
    ])

    pred_file = tmp_path / 'preds.tsv'
    pd.DataFrame([
        {
            'index': 'q1',
            'prediction': 'Answer: A'
        },
        {
            'index': 'q2',
            'prediction': 'Answer: C'
        },
    ]).to_csv(pred_file, sep='\t', index=False)

    res = ds.evaluate(str(pred_file))
    by_cat = res.set_index('Category')['Accuracy'].to_dict()
    assert math.isclose(by_cat['Overall'], 50.0, abs_tol=1e-9)
    assert math.isclose(by_cat['System/central_nervous_system'], 100.0, abs_tol=1e-9)
    assert math.isclose(by_cat['System/respiratory_system'], 0.0, abs_tol=1e-9)
    assert math.isclose(by_cat['Modality/CT'], 100.0, abs_tol=1e-9)
    assert math.isclose(by_cat['Frames/2'], 100.0, abs_tol=1e-9)
    assert ds.report_primary_metric(res) == {'Category=Overall|Accuracy': 50.0}
