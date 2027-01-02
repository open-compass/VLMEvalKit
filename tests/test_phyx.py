"""Regression tests for PhyX answer extraction and scoring."""

import importlib.util
import sys
import types
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture()
def phyx_mod(monkeypatch):
    """Load vlmeval/dataset/utils/phyx.py with minimal package stubs."""
    repo = Path(__file__).resolve().parents[1]

    vlmeval_pkg = types.ModuleType('vlmeval')
    vlmeval_pkg.__path__ = [str(repo / 'vlmeval')]
    monkeypatch.setitem(sys.modules, 'vlmeval', vlmeval_pkg)

    smp_mod = types.ModuleType('vlmeval.smp')
    smp_mod.load = lambda path: pd.read_csv(path, sep='\t')
    monkeypatch.setitem(sys.modules, 'vlmeval.smp', smp_mod)

    ds_pkg = types.ModuleType('vlmeval.dataset')
    ds_pkg.__path__ = [str(repo / 'vlmeval/dataset')]
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset', ds_pkg)

    utils_pkg = types.ModuleType('vlmeval.dataset.utils')
    utils_pkg.__path__ = [str(repo / 'vlmeval/dataset/utils')]
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset.utils', utils_pkg)

    spec = importlib.util.spec_from_file_location(
        'vlmeval.dataset.utils.phyx',
        repo / 'vlmeval/dataset/utils/phyx.py',
    )
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset.utils.phyx', mod)
    spec.loader.exec_module(mod)
    return mod


class _StubJudge:

    def __init__(self, response):
        self.response = response
        self.calls = 0

    def generate(self, prompt, temperature=0.0):
        self.calls += 1
        return self.response


def test_extract_boxed_content_uses_last_complete_box(phyx_mod):
    assert phyx_mod.extract_boxed_content(r'First \boxed{5}. Combining gives \boxed{\frac{25}{1}}.') == r'\frac{25}{1}'
    assert phyx_mod.extract_boxed_content(r'Step 1: \boxed{5}. Step 2: \boxed{25}.') == '25'
    assert phyx_mod.extract_boxed_content(r'\boxed{5} followed by unclosed \boxed{25') == '5'
    assert phyx_mod.extract_boxed_content(r'\boxed{unclosed') is None
    assert phyx_mod.extract_boxed_content('no box here') is None
    assert phyx_mod.extract_boxed_content(None) is None
    assert phyx_mod.extract_boxed_content(float('nan')) is None


@pytest.mark.parametrize(
    'prediction,expected',
    [
        ('Option A is wrong. A block of mass 2 kg slides down. The correct answer is D.', 'D'),
        ("Let's eliminate option B and option C. Answer: D", 'D'),
        ("The correct approach uses Coulomb's law. Answer: D", 'D'),
        ('Option A is incorrect; the correct option is (D).', 'D'),
        ('The answer is not A, the correct answer is D.', 'D'),
        ('Therefore, option B is correct.', 'B'),
        ('**Answer:** **C**', 'C'),
        (r'Option A is wrong, therefore \boxed{D}', 'D'),
        (r'Step 1: \boxed{A}. Step 2: correcting sign gives \boxed{\text{C}}.', 'C'),
        ('First I thought the answer is A, wait rechecking... Therefore the correct answer is D.', 'D'),
        ('D is the correct answer.', 'D'),
        ('(B)', 'B'),
        ('**C**', 'C'),
        ('D: 40 m/s', 'D'),
    ],
)
def test_phyx_mc_extracts_final_choice_from_cot(phyx_mod, prediction, expected):
    line = {'index': 1, 'answer': expected, 'prediction': prediction}
    res = phyx_mod.PhyX_process_line_MC(line)
    assert res['extracted'] == expected
    assert res['match'] == 1


@pytest.mark.parametrize(
    'gt,prediction',
    [
        ('D', 'A: 10 m/s. B: 20 m/s. C: 30 m/s. D: 40 m/s. Therefore, the correct answer is A.'),
        ('A', '**A** is incorrect. The answer is C.'),
        ('D', '**Distance is 10 m**. The answer is A.'),
        ('C', 'Using **C**alculating velocity gives option B.'),
    ],
)
def test_phyx_mc_does_not_match_rejected_or_markdown_substrings(phyx_mod, gt, prediction):
    line = {'index': 2, 'answer': gt, 'prediction': prediction}
    res = phyx_mod.PhyX_process_line_MC(line)
    assert res['extracted'] != gt
    assert res['match'] == 0


def test_phyx_mc_llm_judge_runs_when_cot_concludes_differently_from_early_option(phyx_mod):
    judge = _StubJudge('1')
    line = {
        'index': 3,
        'answer': 'D',
        'prediction': 'Option A is wrong because momentum is not conserved. Therefore, the answer is D.',
    }
    res = phyx_mod.PhyX_auxeval_MC(judge, line)
    assert res['res'] == 1
    assert res['extracted'] == 'D'
    assert judge.calls == 0

    unextracted_judge = _StubJudge('1')
    unextracted_line = {
        'index': 4,
        'answer': 'D',
        'prediction': 'Option A is wrong, and by energy conservation the block reaches height h.',
    }
    res2 = phyx_mod.PhyX_auxeval_MC(unextracted_judge, unextracted_line)
    assert unextracted_judge.calls == 1
    assert res2['res'] == 1


def test_phyx_oe_explicit_wrong_boxed_answer_not_overridden_by_reasoning_substring(phyx_mod):
    line_step = {
        'index': 5,
        'answer': '1',
        'prediction': r'Step 1: F = ma. Step 2: a = 9 m/s^2. Final answer: \boxed{9}',
    }
    res_step = phyx_mod.PhyX_process_line(line_step)
    assert res_step['extracted'] == '9'
    assert res_step['match'] == 0

    line_subnum = {
        'index': 6,
        'answer': '5',
        'prediction': 'The velocity is 50 m/s. \\boxed{50}',
    }
    res_subnum = phyx_mod.PhyX_process_line(line_subnum)
    assert res_subnum['extracted'] == '50'
    assert res_subnum['match'] == 0

    # Even without an explicit marker, bare substring "5" must not match "50" or "-5".
    res_50 = phyx_mod.PhyX_process_line({'index': 7, 'answer': '5', 'prediction': 'The velocity is 50 m/s.'})
    assert res_50['match'] == 0
    res_neg = phyx_mod.PhyX_process_line({'index': 8, 'answer': '5', 'prediction': 'The velocity is -5 m/s.'})
    assert res_neg['match'] == 0
    res_exact = phyx_mod.PhyX_process_line({'index': 9, 'answer': '5', 'prediction': 'The velocity is 5 m/s.'})
    assert res_exact['match'] == 1


def test_phyx_handles_missing_or_non_string_predictions(phyx_mod):
    for bad_pred in (None, float('nan'), pd.NA, 42):
        oe = phyx_mod.PhyX_process_line({'index': 10, 'answer': '42', 'prediction': bad_pred})
        mc = phyx_mod.PhyX_process_line_MC({'index': 11, 'answer': 'A', 'prediction': bad_pred})
        assert oe['match'] in (0, 1)
        assert mc['match'] == 0

    judge_oe = _StubJudge('0')
    res_oe = phyx_mod.PhyX_auxeval(judge_oe, {'index': 12, 'answer': '10', 'prediction': float('nan')})
    assert res_oe['res'] == 0

    judge_mc = _StubJudge('0')
    res_mc = phyx_mod.PhyX_auxeval_MC(judge_mc, {'index': 13, 'answer': 'A', 'prediction': None})
    assert res_mc['res'] == 0


def test_phyx_oe_reasoning_dict_and_last_final_answer(phyx_mod):
    dict_line = {
        'index': 16,
        'answer': '25',
        'prediction': "{'reasoning': 'step 1 \\\\boxed{5}', 'content': 'Therefore \\\\boxed{25}.'}",
    }
    res_dict = phyx_mod.PhyX_process_line(dict_line)
    assert res_dict['extracted'] == '25'
    assert res_dict['match'] == 1

    revised_line = {
        'index': 17,
        'answer': '12',
        'prediction': 'Final answer: 5\nWait, recalculating gives:\nFinal answer: 12',
    }
    res_rev = phyx_mod.PhyX_process_line(revised_line)
    assert res_rev['extracted'] == '12'
    assert res_rev['match'] == 1


def test_phyx_mc_negated_option_and_api_failure(phyx_mod):
    judge = _StubJudge('0')
    res = phyx_mod.PhyX_auxeval_MC(judge, {'index': 18, 'answer': 'A', 'prediction': 'The answer is not A.'})
    assert judge.calls == 1
    assert res['extracted'] == 'The answer is not A.'
    assert res['res'] == 0

    fail_oe = phyx_mod.PhyX_process_line({'index': 19, 'answer': '10', 'prediction': phyx_mod.FAIL_MSG})
    assert fail_oe['match'] == 0
    assert fail_oe['extracted'] == 'Fail to Call API'

    fail_mc = phyx_mod.PhyX_process_line_MC({'index': 20, 'answer': 'A', 'prediction': phyx_mod.FAIL_MSG})
    assert fail_mc['match'] == 0
    assert fail_mc['extracted'] == 'Fail to Call API'


def test_phyx_judge_verdict_not_corrupted_by_negated_one(phyx_mod):
    judge_oe = _StubJudge('0 (not 1)')
    res_oe = phyx_mod.PhyX_auxeval(judge_oe, {'index': 14, 'answer': '10 m/s', 'prediction': '20 m/s'})
    assert res_oe['res'] == 0

    judge_mc = _StubJudge('0, since 1 != 2')
    res_mc = phyx_mod.PhyX_auxeval_MC(
        judge_mc,
        {
            'index': 15,
            'answer': 'A',
            'prediction': 'The block slides down without a letter.'
        },
    )
    assert res_mc['res'] == 0
