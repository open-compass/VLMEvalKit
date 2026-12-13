from pathlib import Path
from runpy import run_path

import pytest

# Load the standalone scorer without importing model backends.
scorer = Path(__file__).resolve().parents[1] / 'vlmeval/dataset/utils/tablevqabench.py'
evaluate_wtq = run_path(str(scorer))['evaluate_wtq']


@pytest.mark.parametrize(
    'answer,prediction,expected',
    [
        ('10', '9.9999999', 1),
        ('9', '9.9999999', 0),
        ('-10', '-9.9999999', 1),
        ('10', '10.0000001', 1),
        ('10', '9.99', 0),
    ],
)
def test_wtq_near_integer_answers(answer, prediction, expected):
    rows = [{'answer': answer, 'prediction': prediction}]
    evaluate_wtq(rows, ['accuracy'])
    assert rows[0]['scores']['accuracy'] == expected
