from pathlib import Path
from runpy import run_path

import pytest

# Load the standalone scorer without importing the model registry.
scorer_path = Path(__file__).resolve().parents[1] / 'vlmeval/dataset/utils/chartx_eval.py'
chartx_scrm_eval = run_path(str(scorer_path))['chartx_scrm_eval']

# ChartX structure item 761.
REFERENCE = r'Gender \t Percentage \n Male \t 45% \n Female \t 55% \n '


@pytest.mark.parametrize('prediction', [
    'Gender,Percentage\nMale,45%\nFemale,55%',
    '```csv\r\n"Gender","Percentage"\r\n"Male","45%"\r\n"Female","55%"\r\n```',
    'Gender\tPercentage\nMale\t45%\nFemale\t55%',
    REFERENCE,
])
def test_chartx_equivalent_structure_tables(prediction):
    scores = chartx_scrm_eval([prediction], [REFERENCE])
    assert scores == pytest.approx({'SCRM': 1, 'AP50_Strict': 1})


def test_chartx_wrong_cell_still_counts_as_a_mismatch():
    prediction = 'Gender,Percentage\nMale,45%\nFemale,40%'
    assert chartx_scrm_eval([prediction], [REFERENCE]) == {'SCRM': 0, 'AP50_Strict': 0}


def test_chartx_keeps_trailing_empty_tsv_cells():
    # Items 1694 and 1706 end with two empty fields.
    reference = r'Category\tValue\nCloud Computing\t64.0\n\t\n'
    prediction = 'Category\tValue\nCloud Computing\t64.0\n\t\n'
    assert chartx_scrm_eval([prediction], [reference])['SCRM'] == pytest.approx(1)
