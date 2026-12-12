"""is_equal in the MATH-Vision and LENS judges warns when the answer is not a string.

The check read ``not isinstance(asw, str) != str``. ``not`` binds looser than
``!=``, so that is ``not (isinstance(asw, str) != str)``: a bool compared with
the ``str`` type is always unequal, so the left side was always False and a
non-string prediction never produced the warning.
"""
import importlib.util
import sys
import types
from pathlib import Path

import pytest

UTILS = Path(__file__).resolve().parents[1] / 'vlmeval' / 'dataset' / 'utils'


def _load(monkeypatch, name):
    vlmeval = types.ModuleType('vlmeval')
    vlmeval.__path__ = []
    smp = types.ModuleType('vlmeval.smp')
    smp.load = lambda *a, **k: None
    smp.get_logger = lambda name: __import__('logging').getLogger(name)
    utils = types.ModuleType('vlmeval.utils')
    utils.can_infer = lambda *a, **k: None
    latex = types.ModuleType('latex2sympy2_extended')

    def latex2sympy(text):
        raise ValueError(text)

    latex.latex2sympy = latex2sympy
    timeout = types.ModuleType('timeout_decorator')
    timeout.timeout = lambda *a, **k: (lambda fn: fn)
    for mod_name, mod in {
        'vlmeval': vlmeval,
        'vlmeval.smp': smp,
        'vlmeval.utils': utils,
        'latex2sympy2_extended': latex,
        'timeout_decorator': timeout,
    }.items():
        monkeypatch.setitem(sys.modules, mod_name, mod)
    spec = importlib.util.spec_from_file_location(f'_judge_{name}', UTILS / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('name', ['mathv', 'lens'])
def test_string_inputs_do_not_warn(monkeypatch, capsys, name):
    module = _load(monkeypatch, name)
    assert module.is_equal('0.5', '1/2') is True
    assert module.is_equal('3', '4') is False
    assert 'not string' not in capsys.readouterr().out


@pytest.mark.parametrize('name', ['mathv', 'lens'])
def test_non_string_input_still_warns(monkeypatch, capsys, name):
    module = _load(monkeypatch, name)
    assert module.is_equal(2, '2') is True
    assert 'Warning: input is not string' in capsys.readouterr().out
