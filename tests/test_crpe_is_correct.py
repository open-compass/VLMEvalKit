"""CRPE's is_correct scores an empty prediction as wrong instead of raising."""
import importlib.util
from pathlib import Path

CRPE = Path(__file__).resolve().parents[1] / 'vlmeval' / 'dataset' / 'utils' / 'crpe.py'


def _is_correct():
    spec = importlib.util.spec_from_file_location('_crpe', CRPE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.is_correct


def test_empty_prediction_is_incorrect():
    is_correct = _is_correct()
    # Called as is_correct(answers, predict) by CRPE.evaluate.
    assert is_correct('A. a dog', '') is False
    assert is_correct('dog', '') is False


def test_empty_answer_is_incorrect():
    assert _is_correct()('', 'A') is False


def test_existing_matches_unchanged():
    is_correct = _is_correct()
    assert is_correct('A. a dog', 'A') is True
    assert is_correct('B. a cat', 'A. a dog') is False
    assert is_correct('A. a dog', 'A. a dog') is True
