"""Regression test for Omni3DBench scoring of empty model responses."""
import os
import tempfile

import pandas as pd

# vlmeval creates its data root at import time, so point it at a writable directory first
if not os.path.exists(os.environ.get('LMUData', '')):
    os.environ['LMUData'] = tempfile.mkdtemp()

from vlmeval.dataset import Omni3DBench  # noqa: E402


def test_evaluate_empty_prediction_counts_as_wrong(tmp_path):
    """An empty response (read back as NaN) is wrong for every answer type, not a crash."""
    eval_file = str(tmp_path / 'omni3dbench_pred.xlsx')
    pd.DataFrame({
        'index': [0, 1, 2, 3, 4, 5, 6, 7],
        'answer_type': ['int', 'int', 'str', 'str', 'str', 'str', 'float', 'float'],
        'answer': [3, 2, 'yes', 'yes', 'cat', 'cat', 2.0, 2.0],
        'prediction': ['<ans>3</ans>', '', '<ans>yes</ans>', '', '<ans>cat</ans>', '',
                       '<ans>2</ans>', ''],
    }).to_excel(eval_file, index=False)

    res = Omni3DBench.evaluate(eval_file)
    assert res['Numeric (count) Accuracy'][0] == 0.5
    assert res['Yes/No Accuracy'][0] == 0.5
    assert res['Multiple Choice Accuracy'][0] == 0.5
    assert res['Numeric (other) Mean Relative Accuracy'][0] == 0.5
