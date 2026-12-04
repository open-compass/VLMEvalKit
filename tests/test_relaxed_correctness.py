import pytest

from vlmeval.dataset.utils.vqa_eval import relaxed_correctness


@pytest.mark.parametrize('target,prediction', [('0', '0.0'), ('0.0', '-0'), ('0%', '0')])
def test_equivalent_numeric_zero(target, prediction):
    assert relaxed_correctness(target, prediction)


@pytest.mark.parametrize('prediction', ['0.01', '-0.01', 'not a number'])
def test_zero_target_has_no_nonzero_tolerance(prediction):
    assert not relaxed_correctness('0', prediction)


@pytest.mark.parametrize('target,prediction,correct', [
    ('100', '105', True),
    ('100', '106', False),
    ('-100', '-95', True),
    ('20%', '0.2', True),
    ('Blue', 'blue', True),
    ('Blue', 'red', False),
])
def test_nonzero_and_text_answers(target, prediction, correct):
    assert relaxed_correctness(target, prediction) is correct
