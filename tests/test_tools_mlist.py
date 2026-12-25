"""Tests for ``vlmutil mlist`` (vlmeval/tools.py), with the heavy imports stubbed."""
import importlib.util
import sys
from pathlib import Path
from unittest import mock

import pytest


@pytest.fixture
def tools(monkeypatch):
    config = mock.MagicMock()
    config.api_models = {'GPT4o': None}
    config.qwen_series = {'qwen_base': None, 'qwen_chat': None}
    for name in ('vlmeval', 'vlmeval.dataset', 'vlmeval.smp'):
        monkeypatch.setitem(sys.modules, name, mock.MagicMock())
    monkeypatch.setitem(sys.modules, 'vlmeval.config', config)
    for name in config_series():
        if name != 'qwen_series':
            setattr(config, name, {})

    path = Path(__file__).parent.parent / 'vlmeval' / 'tools.py'
    spec = importlib.util.spec_from_file_location('vlmeval_tools', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def config_series():
    return [f'{x}_series' for x in (
        'cambrian', 'chameleon', 'deepseekvl', 'idefics', 'instructblip', 'internvl', 'janus',
        'llava', 'mantis', 'minigpt4', 'ovis', 'qwen', 'vila', 'wemm', 'xcomposer', 'xtuner',
        'yivl')]


def test_mlist_returns_model_names(tools):
    assert tools.MLIST('api') == ['GPT4o']
    assert tools.MLIST('4.33.0')[:2] == ['qwen_base', 'qwen_chat']
    assert 'emu2_chat' in tools.MLIST('4.37.0', 'large')
