import importlib.util
import os
import sys
from types import ModuleType
from unittest.mock import Mock

import pytest


@pytest.fixture
def run_module(monkeypatch):
    monkeypatch.setitem(sys.modules, 'pandas', Mock())
    package = ModuleType('vlmeval')
    package.__path__ = []
    monkeypatch.setitem(sys.modules, 'vlmeval', package)
    for name in (
        'api', 'config', 'dataset', 'dataset.utils.repeat', 'inference',
        'inference_mt', 'inference_video', 'smp', 'utils.result_transfer',
        'vlm',
    ):
        module = Mock()
        monkeypatch.setitem(sys.modules, f'vlmeval.{name}', module)
        if '.' not in name:
            setattr(package, name, module)

    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    monkeypatch.setenv('LOCAL_WORLD_SIZE', '1')
    monkeypatch.setenv('WORLD_SIZE', '2')
    spec = importlib.util.spec_from_file_location('run', 'run.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('constructor_fails', [False, True])
def test_build_configured_registry_model_restores_world_size(run_module, monkeypatch, constructor_fails):
    model = object()

    def build_model():
        assert 'WORLD_SIZE' not in os.environ
        if constructor_fails:
            raise RuntimeError('model load failed')
        return model

    monkeypatch.setitem(run_module.__dict__, 'supported_VLM', {'example': build_model})
    config = {'example': {}}
    if constructor_fails:
        with pytest.raises(RuntimeError, match='model load failed'):
            run_module.build_model_from_config(config, 'example')
    else:
        assert run_module.build_model_from_config(config, 'example') is model

    assert os.environ.get('WORLD_SIZE') == '2'
