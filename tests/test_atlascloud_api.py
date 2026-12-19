"""Tests for the Atlas Cloud API provider (vlmeval/api/atlascloud.py).

Like test_litellm_api.py, this stubs vlmeval.smp and vlmeval.api.base so only
atlascloud.py is exercised; requests.post is mocked, so no network is used.
"""
import importlib.util
import json
import logging
import sys
import types
from unittest import mock

import pytest


@pytest.fixture(autouse=True)
def _stub_vlmeval(monkeypatch):
    vlmeval = types.ModuleType('vlmeval')
    vlmeval.__path__ = []
    monkeypatch.setitem(sys.modules, 'vlmeval', vlmeval)

    smp = types.ModuleType('vlmeval.smp')
    smp.concat_images_vlmeval = lambda *a, **k: None
    smp.get_logger = lambda name: logging.getLogger(name)
    smp.parse_file = lambda x: (None, x)
    smp.encode_image_to_base64 = mock.MagicMock(return_value='c3R1Yg==')
    monkeypatch.setitem(sys.modules, 'vlmeval.smp', smp)
    vlmeval.smp = smp

    base_spec = importlib.util.spec_from_file_location('vlmeval.api.base', 'vlmeval/api/base.py')
    base_mod = importlib.util.module_from_spec(base_spec)
    monkeypatch.setitem(sys.modules, 'vlmeval.api.base', base_mod)
    base_spec.loader.exec_module(base_mod)
    yield


def _load_module():
    spec = importlib.util.spec_from_file_location('vlmeval.api.atlascloud', 'vlmeval/api/atlascloud.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules['vlmeval.api.atlascloud'] = mod
    spec.loader.exec_module(mod)
    return mod


def _response(body, status=200):
    resp = mock.MagicMock()
    resp.status_code = status
    resp.json.return_value = body
    resp.text = json.dumps(body)
    return resp


def test_default_model_is_an_atlas_vision_model(monkeypatch):
    monkeypatch.setenv('ATLASCLOUD_API_KEY', 'test-key')
    mod = _load_module()
    api = mod.AtlasCloudAPI(verbose=False)
    assert api.model == 'qwen/qwen3.5-397b-a17b'
    assert api.api_base == 'https://api.atlascloud.ai/v1/chat/completions'


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv('ATLASCLOUD_API_KEY', raising=False)
    mod = _load_module()
    with pytest.raises(ValueError, match='ATLASCLOUD_API_KEY'):
        mod.AtlasCloudAPI(verbose=False)


def test_image_request_payload_and_reasoning_fallback(monkeypatch, tmp_path):
    from PIL import Image

    img = tmp_path / 'red.png'
    Image.new('RGB', (8, 8), (255, 0, 0)).save(img)
    monkeypatch.setenv('ATLASCLOUD_API_KEY', 'test-key')
    mod = _load_module()
    api = mod.AtlasCloudAPI(model='qwen/qwen3.6-35b-a3b', verbose=False)

    body = {'choices': [{'message': {'content': '', 'reasoning_content': 'Red'}}]}
    with mock.patch.object(mod.requests, 'post', return_value=_response(body)) as post:
        code, answer, _ = api.generate_inner([
            {'type': 'image', 'value': str(img)},
            {'type': 'text', 'value': 'What colour is this image?'},
        ])

    assert (code, answer) == (0, 'Red')
    sent = json.loads(post.call_args.kwargs['data'])
    assert post.call_args.kwargs['headers']['Authorization'] == 'Bearer test-key'
    assert sent['model'] == 'qwen/qwen3.6-35b-a3b'
    content = sent['messages'][0]['content']
    assert content[0] == {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,c3R1Yg=='}}
    assert content[1] == {'type': 'text', 'text': 'What colour is this image?'}
