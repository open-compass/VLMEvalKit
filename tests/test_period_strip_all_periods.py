"""Answer normalization strips every sentence period, not only the first 32.

``periodStrip.sub('', outText, re.UNICODE)`` passed ``re.UNICODE`` (32) as the
positional ``count`` argument of ``Pattern.sub``, so only the first 32 periods
were removed. In a long response the final "yes." then stayed "yes." and
``YOrN_Extraction`` no longer recognised it.
"""
import importlib.util
import sys
import types
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
LONG = 'This is a sentence. ' * 40 + 'So the answer is yes.'


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _misc():
    stubs = {
        'pandas': types.ModuleType('pandas'),
        'huggingface_hub': types.ModuleType('huggingface_hub'),
        'huggingface_hub.utils': types.ModuleType('huggingface_hub.utils'),
        'huggingface_hub.utils._cache_manager': types.ModuleType('huggingface_hub.utils._cache_manager'),
        'sty': types.ModuleType('sty'),
    }
    stubs['huggingface_hub.utils._cache_manager']._scan_cached_repo = None
    stubs['sty'].fg = None
    with mock.patch.dict(sys.modules, stubs):
        return _load('_misc_under_test', ROOT / 'vlmeval' / 'smp' / 'misc.py')


def test_process_punctuation_strips_every_period():
    out = _misc().process_punctuation(LONG)
    assert '.' not in out
    assert out.split()[-1] == 'yes'


def test_process_punctuation_keeps_decimal_points():
    assert _misc().process_punctuation('It costs 3.5 dollars. ' * 40).count('3.5') == 40


def test_mmniah_vqa_eval_strips_every_period():
    mmniah = _load('_mmniah_under_test', ROOT / 'vlmeval' / 'dataset' / 'utils' / 'mmniah.py')
    out = mmniah.VQAEval().processPunctuation(LONG)
    assert '.' not in out
