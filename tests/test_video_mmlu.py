from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest


@pytest.fixture(scope='module')
def prepare_score_prompt():
    # Load the prompt helper without importing the model and dataset registries.
    path = Path(__file__).resolve().parents[1] / 'vlmeval/dataset/utils/video_mmlu.py'
    with patch.dict('sys.modules', {'vlmeval.smp': SimpleNamespace(load=None)}):
        return run_path(str(path))['prepare_score_prompt']


def test_qa_prompt_uses_direct_prediction(prepare_score_prompt):
    row = pd.Series({'question': 'What is 2 + 2?', 'answer': '4', 'prediction': '5'})

    prompt = prepare_score_prompt(row)

    assert 'Correct Answer: 4\n' in prompt
    assert 'Predicted Answer: 5\n' in prompt


@pytest.mark.parametrize('response', ['Four.', ''])
def test_caption_prompt_uses_generated_answer(prepare_score_prompt, response):
    row = {
        'question': 'What is 2 + 2?',
        'answer': '4',
        'prediction': 'The teacher writes an equation on the board.',
        'pred_response': response,
    }

    prompt = prepare_score_prompt(row)

    assert f'Predicted Answer: {response}\n' in prompt
    assert row['prediction'] not in prompt
