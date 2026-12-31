"""Offline regressions for PhyX multiple-choice answer extraction.

Contract:
* The rule based judge (``valid_type: STR``) accepts a prediction only when,
  after stripping decoration, it is exactly one option letter. PhyX's
  multiple-choice prompt asks for "the correct OPTION LETTER ONLY", so this is
  the only shape the rules need to cover.
* The LLM judge receives the untouched prediction. No regex mines a letter out
  of a rationale any more, because a positional match can latch onto an
  enumerated distractor (``A) ... the correct option is D.``) and would hide
  the reasoning from the judge.
"""
import importlib.util
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]

LONG_RATIONALES = [
    ('D', 'Let me check each answer choice. A) 10 N assumes the pulley is frictionless. '
          'Therefore the correct option is D.'),
    ('C', 'Option A is 5 m/s, option B is 7 m/s. The correct answer is C.'),
    ('D', 'Therefore, the correct option is D. Option A is incorrect because it assumes a '
          'frictionless pulley.'),
    ('C', 'A: 12 m/s was the earlier estimate. The correct answer is C.'),
]


@pytest.fixture(scope='module')
def phyx():
    if 'vlmeval' not in sys.modules:
        pkg = types.ModuleType('vlmeval')
        pkg.__path__ = []
        sys.modules['vlmeval'] = pkg
    if 'vlmeval.smp' not in sys.modules:
        smp = types.ModuleType('vlmeval.smp')
        smp.load = lambda *a, **k: None       # only used by PhyX_acc
        sys.modules['vlmeval.smp'] = smp

    spec = importlib.util.spec_from_file_location(
        'phyx_under_test', REPO / 'vlmeval/dataset/utils/phyx.py'
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _line(answer, prediction):
    return pd.Series({'index': 0, 'answer': answer, 'prediction': prediction})


class DummyJudge:
    """Records the prompts it is given and replays canned replies."""

    def __init__(self, replies=None):
        self.calls = []
        self.replies = replies or ['Judegement: 1']

    def generate(self, prompt, **kwargs):
        self.calls.append(prompt)
        # stay on the last reply once the list is exhausted
        return self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]


# --------------------------------------------------------------------------- #
# Rule based (STR) path
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('prediction', ['A', 'a', ' A ', 'A.', '(A)', '**A**', '"A"',
                                        'A:', '**A)**', 'A\n', '（A）'])
def test_bare_letter_is_matched(phyx, prediction):
    ret = phyx.PhyX_process_line_MC(_line('A', prediction))
    assert ret['extracted'] == 'A'
    assert ret['match'] == 1


@pytest.mark.parametrize('answer, prediction', [('A', 'B'), ('D', 'a'), ('C', '(b)')])
def test_bare_letter_mismatch_stays_wrong(phyx, answer, prediction):
    ret = phyx.PhyX_process_line_MC(_line(answer, prediction))
    assert ret['match'] == 0


@pytest.mark.parametrize('answer, prediction', LONG_RATIONALES + [
    ('A', 'The correct answer is A.'),
    ('A', 'Answer: A'),
    ('A', 'Option A'),
    ('A', 'A: 28.5'),
    ('A', 'A, 28.5 degrees'),
    ('A', 'A or B'),
    ('A', 'I cannot determine the answer from this diagram.'),
])
def test_non_bare_predictions_are_left_to_the_judge(phyx, answer, prediction):
    ret = phyx.PhyX_process_line_MC(_line(answer, prediction))
    assert ret['extracted'] == 'SAME as predict'
    assert ret['match'] == 0


def test_api_failure_is_still_reported(phyx):
    ret = phyx.PhyX_process_line_MC(_line('A', phyx.FAIL_MSG))
    assert ret['extracted'] == 'Fail to Call API'
    assert ret['match'] == 0


# --------------------------------------------------------------------------- #
# LLM judge path
# --------------------------------------------------------------------------- #
def test_llm_bare_letter_skips_the_judge(phyx):
    judge = DummyJudge()
    correct = phyx.PhyX_auxeval_MC(judge, _line('A', '(a)'))
    assert (correct['res'], correct['extracted']) == (1, 'A')
    assert judge.calls == []

    wrong = phyx.PhyX_auxeval_MC(judge, _line('C', 'A'))
    assert (wrong['res'], wrong['extracted']) == (0, 'A')
    assert judge.calls == []


@pytest.mark.parametrize('answer, prediction', LONG_RATIONALES)
def test_llm_judge_sees_the_raw_prediction(phyx, answer, prediction):
    judge = DummyJudge(['Judegement: 1'])
    ret = phyx.PhyX_auxeval_MC(judge, _line(answer, prediction))
    assert len(judge.calls) == 1
    # the untouched reasoning, not a regex-mined letter, reaches the prompt
    assert prediction in judge.calls[0]
    assert ret['res'] == 1
    assert ret['extracted'] == prediction


@pytest.mark.parametrize('reply, expected', [('Judegement: 1', 1), ('Judegement: 0', 0)])
def test_llm_judge_verdict_is_used(phyx, reply, expected):
    judge = DummyJudge([reply])
    ret = phyx.PhyX_auxeval_MC(judge, _line('D', 'The answer follows from the diagram.'))
    assert ret['res'] == expected


def test_llm_failure_returns_fail_msg(phyx):
    judge = DummyJudge([phyx.FAIL_MSG])          # every retry fails
    ret = phyx.PhyX_auxeval_MC(judge, _line('D', 'The answer follows from the diagram.'))
    assert ret['res'] == 0
    assert ret['extracted'] == phyx.FAIL_MSG
    assert len(judge.calls) == 5


def test_llm_api_failure_prediction_is_short_circuited(phyx):
    judge = DummyJudge()
    ret = phyx.PhyX_auxeval_MC(judge, _line('A', phyx.FAIL_MSG))
    assert ret['res'] == 0
    assert ret['extracted'] == phyx.FAIL_MSG
    assert judge.calls == []
