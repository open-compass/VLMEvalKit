import importlib.util
import logging
import sys
import types

import pandas as pd  # noqa: F401
import pytest
from PIL import Image


@pytest.fixture
def smp_vlm(monkeypatch):
    vlmeval = types.ModuleType('vlmeval')
    vlmeval.__path__ = ['vlmeval']

    smp = types.ModuleType('vlmeval.smp')
    smp.__path__ = ['vlmeval/smp']

    smp_log = types.ModuleType('vlmeval.smp.log')
    smp_log.get_logger = lambda name: logging.getLogger(name)

    monkeypatch.setitem(sys.modules, 'vlmeval', vlmeval)
    monkeypatch.setitem(sys.modules, 'vlmeval.smp', smp)
    monkeypatch.setitem(sys.modules, 'vlmeval.smp.log', smp_log)

    spec = importlib.util.spec_from_file_location(
        'vlmeval.smp.vlm',
        'vlmeval/smp/vlm.py',
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, 'vlmeval.smp.vlm', module)
    spec.loader.exec_module(module)
    return module


def test_decode_base64_to_image_file_allows_bare_filename(smp_vlm, tmp_path, monkeypatch):
    img = Image.new('RGB', (120, 100), color=(10, 20, 30))
    b64 = smp_vlm.encode_image_to_base64(img, fmt='PNG')

    monkeypatch.chdir(tmp_path)
    smp_vlm.decode_base64_to_image_file(b64, 'bare_output.png')

    saved = tmp_path / 'bare_output.png'
    assert saved.exists()
    with Image.open(saved) as loaded:
        assert loaded.size == (120, 100)


def test_resize_image_by_factor_clamps_minimum_dimension(smp_vlm):
    img = Image.new('RGB', (1000, 4), color=(100, 150, 200))

    resized = smp_vlm.resize_image_by_factor(img, factor=0.1)
    assert resized.size == (100, 1)


def test_encode_image_to_base64_handles_extreme_aspect_and_tiny_max_size(smp_vlm, monkeypatch):
    monkeypatch.setenv('VLMEVAL_MIN_IMAGE_EDGE', '1')
    img = Image.new('RGB', (600, 3), color=(50, 100, 150))

    encoded = smp_vlm.encode_image_to_base64(img, fmt='PNG', max_file_size=10)
    decoded = smp_vlm.decode_base64_to_image(encoded)
    assert decoded.size == (1, 1)


def test_rescale_img_clamps_zero_dim_and_rejects_both_negative(smp_vlm):
    img = Image.new('RGB', (1000, 2), color=(1, 2, 3))

    rescaled_w = smp_vlm.rescale_img(img, tgt=(100, -1))
    assert rescaled_w.size == (100, 1)

    tall_img = Image.new('RGB', (2, 1000), color=(1, 2, 3))
    rescaled_h = smp_vlm.rescale_img(tall_img, tgt=(-1, 100))
    assert rescaled_h.size == (1, 100)

    with pytest.raises(ValueError, match='positive'):
        smp_vlm.rescale_img(img, tgt=(-1, -1))
