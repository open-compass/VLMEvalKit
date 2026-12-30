import runpy
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import pandas as pd
import pytest


@pytest.fixture
def score():
    # Load the scorer and its logger without importing the model registry.
    root = Path(__file__).resolve().parents[1] / 'vlmeval'
    smp = ModuleType('vlmeval.smp')
    smp.__path__ = [str(root / 'smp')]
    with patch.dict('sys.modules', {'vlmeval.smp': smp}):
        return runpy.run_path(str(root / 'dataset/utils/llavabench.py'))['LLaVABench_score']


def test_failed_judgments_do_not_change_the_means(score, caplog):
    data = pd.DataFrame({
        'category': ['conv', 'conv', 'detail'],
        'gpt4_score': [8, -1, 10],
        'score': [4, -1, 8],
    })

    result = score(data).set_index('split')

    assert '1 failed LLaVABench' in caplog.text
    assert result.loc['conv'].tolist() == [50, 40, 80]
    assert result.loc['detail'].tolist() == [80, 80, 100]
    assert result.loc['overall'].tolist() == pytest.approx([100 * 12 / 18, 60, 90])


def test_all_failed_judgments_keep_unscored_rows(score):
    data = pd.DataFrame({'category': ['conv'], 'gpt4_score': [-1], 'score': [-1]})

    result = score(data).set_index('split')

    assert set(result.index) == {'overall', 'conv'}
    assert result.isna().all().all()


def test_zero_reference_does_not_produce_infinity(score):
    data = pd.DataFrame({'category': ['conv'], 'gpt4_score': [0], 'score': [4]})

    result = score(data).set_index('split')

    assert result['Relative Score (main)'].isna().all()
    assert result.loc['overall', 'VLM Score'] == 40
    assert result.loc['overall', 'GPT4 Score'] == 0
