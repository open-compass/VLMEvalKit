import importlib
import json
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import pytest


@pytest.fixture(scope="module")
def megabench():
    # Skip package initializers that load unrelated model and dataset dependencies.
    root = Path(__file__).resolve().parents[1]
    packages = {}
    for name in ("vlmeval", "vlmeval.dataset", "vlmeval.dataset.utils"):
        package = ModuleType(name)
        package.__path__ = [str(root.joinpath(*name.split(".")))]
        packages[name] = package

    with patch.dict(sys.modules, packages):
        yield importlib.import_module("vlmeval.dataset.utils.megabench")


@pytest.mark.parametrize(
    ("prediction", "expected"),
    [([], 0), (["74"], 1), (["49"], 0), (["74", "49"], 0.5)],
)
def test_ishihara_set_precision_requires_a_prediction(megabench, prediction, expected):
    # MEGA-Bench core/test sample 3206 labels normal vision as ["74"].
    response = megabench.ResponseParseType.JSON.parse(json.dumps({"normal_vision": prediction}))
    score = megabench.MetricType.SET_PRECISION.match(response["normal_vision"], '["74"]')
    assert score == expected


def test_ishihara_explicit_blank_is_a_valid_answer(megabench):
    # A listed empty string is an answer in sample 3208, unlike an empty list.
    response = megabench.ResponseParseType.JSON.parse('{"protanopia": [""]}')
    assert megabench.MetricType.SET_PRECISION.match(response["protanopia"], '[""]') == 1


def test_empty_prediction_matches_an_empty_reference(megabench):
    assert megabench.MetricType.SET_PRECISION.match([], "[]") == 1
