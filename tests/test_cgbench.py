"""Regression tests for the two CG-Bench open-ended judging stages."""

import importlib.util
import sys
import types
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture()
def cgbench(monkeypatch):
    # Avoid initializing the model registry for offline scoring tests.
    smp = types.ModuleType('vlmeval.smp')
    smp.load = pd.read_csv
    monkeypatch.setitem(sys.modules, 'vlmeval.smp', smp)
    path = Path(__file__).resolve().parents[1] / 'vlmeval/dataset/utils/cgbench.py'
    spec = importlib.util.spec_from_file_location('cgbench', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_quoted_choices_reach_both_judging_stages(cgbench):
    rows = pd.DataFrame({'qid': [11, 12, 13]})
    answers = {
        11: '```json\n{"result": "0"}\n```',
        12: '```json\n{"result": 1}\n```',
        13: '```json\n{"result": "2"}\n```',
    }
    first = cgbench.save_step_1_steps(rows, answers)
    assert first[first['step_1_result'].isin([0, 1])]['score'].tolist() == [0, 1]
    visual = first[first['step_1_result'] == 2].copy()
    assert visual['qid'].tolist() == [13]
    second = cgbench.save_step_2_steps(visual, {13: '```json\n{"result": "1"}\n```'})
    assert second['score'].tolist() == [1]


@pytest.mark.parametrize('choice, step', [('2', 2), ('3', 1), ('true', 1), ('null', 1), ('"10"', 2), ('-1', 1)])
def test_invalid_judge_choices_use_failure_score(cgbench, choice, step):
    response = '```json\n{"result": ' + choice + '}\n```'
    assert cgbench.post_process_eval_open(response, step) == -1


def test_plain_text_judge_fallback(cgbench):
    assert cgbench.post_process_eval_open('Choice: 2', 1) == 2
    assert cgbench.post_process_eval_open('Choice: 2', 2) == -1
    assert cgbench.post_process_eval_open(cgbench.FAIL_MSG, 1) == -1
