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
def test_versioned_name_uses_longest_supported_key(cls, name):
    ds = cls('X', model=name)
    keys = [k for k in cls.SUPPORTED_MODELS if k in name]
    key = max(keys, key=len)
    assert (ds.concat_num, ds.column_num) == cls.SUPPORTED_MODELS[key]


@pytest.mark.parametrize('cls', CLASSES)
def test_exact_and_unsupported_names(cls):
    ds = cls('X', model='GPT4o_HIGH')
    assert (ds.concat_num, ds.column_num) == cls.SUPPORTED_MODELS['GPT4o_HIGH']
    with pytest.raises(AssertionError):
        cls('X', model='Qwen2-VL')
