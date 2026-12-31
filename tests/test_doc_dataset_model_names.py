"""Regression tests: versioned GPT-4 model names on DUDE / SlideVQA / MMLongBench_DOC."""

import os
import sys
import tempfile
from unittest.mock import MagicMock

import pytest

os.environ.setdefault('LMUData', tempfile.mkdtemp())

if 'decord' not in sys.modules:
    try:
        import decord  # noqa: F401
    except ImportError:
        sys.modules['decord'] = MagicMock()

from vlmeval.dataset.dude import DUDE  # noqa: E402
from vlmeval.dataset.mmlongbenchdoc import MMLongBenchDoc  # noqa: E402
from vlmeval.dataset.slidevqa import SlideVQA  # noqa: E402

CLASSES = [DUDE, SlideVQA, MMLongBenchDoc]
NAMES = ['GPT4o_20241120', 'GPT4o_20240806', 'GPT4V_20240409', 'GPT4V_20240409_HIGH',
         'GPT4.5', 'ChatGPT4o', 'LiteLLM_GPT4o', 'LiteLLM_GPT4o_Mini']


@pytest.fixture(autouse=True)
def no_dataset_load(monkeypatch):
    for cls in CLASSES:
        monkeypatch.setattr(cls.__mro__[1], '__init__', lambda self, *a, **k: None)


@pytest.mark.parametrize('cls', CLASSES)
@pytest.mark.parametrize('name', NAMES)
def test_versioned_name_resolves(cls, name):
    ds = cls('X', model=name)
    assert (ds.concat_num, ds.column_num) == (1, 1)


@pytest.mark.parametrize('cls', CLASSES)
def test_exact_and_unsupported_names(cls):
    for name, settings in cls.SUPPORTED_MODELS.items():
        ds = cls('X', model=name)
        assert (ds.concat_num, ds.column_num) == settings
    with pytest.raises(AssertionError):
        cls('X', model='Qwen2-VL')
