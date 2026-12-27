import pandas as pd
import pytest

from vlmeval.dataset import MMMUProDataset


@pytest.fixture(params=['MMMU_Pro_10c_COT', 'MMMU_Pro_V_COT'])
def mmmu_pro(request):
    class LocalDataset(MMMUProDataset):

        def load_data(self, dataset):
            return pd.DataFrame([dict(index=1, image_path='unused.png', question='Choose one', A='red', B='blue')])

    return LocalDataset(dataset=request.param, skip_noimg=False)


def test_final_display_answer(mmmu_pro):
    parse = mmmu_pro.cot_postproc
    for answer in (r'\[ \text{Answer: B} \]', '\\[\n  \\text{Answer: B}\n\\]'):
        assert parse('Compare A and B.\n' + answer) == 'B'
        assert parse('Answer: A\n' + answer) == 'B'
        assert parse(answer + '\nAnswer: A') == 'A'


def test_invalid_display_answer(mmmu_pro):
    for response in (r'\[ \text{Answer: B or C} \]', r'\[ \text{Answer: B} \] is an example.', r'\[ \text{Answer: B}'):
        assert mmmu_pro.cot_postproc(response) == response
