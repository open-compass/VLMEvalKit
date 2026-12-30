"""VQA-RAD scoring: closed accuracy, open exact match and open token recall."""

import pandas as pd
import pytest

from vlmeval.dataset.vqa_rad import VQA_RAD, normalize_answer, score_closed, score_open


@pytest.mark.parametrize(
    "prediction, answer, expected",
    [
        ("Yes", "yes", 1.0),
        ("Yes, the liver is enlarged.", "yes", 1.0),
        ("No.", "yes", 0.0),
        ("not sure, yes", "yes", 0.0),
        ("Right", "right", 1.0),
        ("the right side", "right", 0.0),
        ("X-ray", "x-ray", 1.0),
    ],
)
def test_score_closed(prediction, answer, expected):
    assert score_closed(prediction, answer) == expected


@pytest.mark.parametrize(
    "prediction, answer, exact, recall",
    [
        ("Right upper lobe", "right upper lobe", 1.0, 1.0),
        ("the right lobe", "right upper lobe", 0.0, 2 / 3),
        ("pneumothorax", "left pneumothorax", 0.0, 0.5),
        ("", "liver", 0.0, 0.0),
    ],
)
def test_score_open(prediction, answer, exact, recall):
    assert score_open(prediction, answer) == (exact, pytest.approx(recall))


def test_normalize_answer_drops_case_punctuation_and_articles():
    assert normalize_answer(" The Left Kidney. ") == "left kidney"


def test_evaluate_reports_closed_open_and_organ(tmp_path):
    data = pd.DataFrame(
        {
            "index": [0, 1, 2, 3],
            "question": ["q"] * 4,
            "answer": ["yes", "no", "liver", "left lung"],
            "prediction": ["Yes, it is.", "yes", "liver", "lung"],
            "category": ["closed", "closed", "open", "open"],
            "image_organ": ["abd", "chest", "abd", "chest"],
        }
    )
    eval_file = tmp_path / "Model_VQA_RAD.xlsx"
    data.to_excel(eval_file, index=False)

    dataset = VQA_RAD.__new__(VQA_RAD)
    dataset.dataset_name = "VQA_RAD"
    result = dataset.evaluate(str(eval_file)).iloc[0]

    assert result["Overall"] == 50.0
    assert result["Closed"] == 50.0
    assert result["Open"] == 50.0
    assert result["Open (recall)"] == 75.0
    assert result["Overall (abd)"] == 100.0
    assert result["Overall (chest)"] == 0.0
