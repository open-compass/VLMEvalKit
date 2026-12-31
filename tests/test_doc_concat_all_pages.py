"""Regression tests: DUDE / SlideVQA keep every composite image when column_num == -1."""

import importlib
import os
import sys
import types
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image, ImageFont


def _stub_module(monkeypatch, name, package_dir=None, **attrs):
    mod = types.ModuleType(name)
    if package_dir is not None:
        mod.__path__ = [str(package_dir)]

    def _getattr(attr):
        if attr.startswith('__'):
            raise AttributeError(attr)
        return lambda *args, **kwargs: None

    mod.__getattr__ = _getattr
    for key, value in attrs.items():
        setattr(mod, key, value)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


@pytest.fixture()
def doc_datasets(monkeypatch):
    """Load DUDE, SlideVQA and MMLongBench-Doc with minimal package stubs."""
    repo = Path(__file__).resolve().parents[1]

    class ImageBaseDataset:
        pass

    def _save(image, path):
        image.save(path)

    _stub_module(monkeypatch, 'vlmeval', repo / 'vlmeval')
    _stub_module(
        monkeypatch,
        'vlmeval.smp',
        listinstr=lambda lst, s: any(x in s for x in lst),
        read_ok=os.path.exists,
        toliststr=lambda s: list(s) if isinstance(s, list) else [s],
        encode_image_to_base64=lambda image: image,
        decode_base64_to_image_file=_save,
    )
    _stub_module(monkeypatch, 'vlmeval.dataset', repo / 'vlmeval/dataset')
    _stub_module(monkeypatch, 'vlmeval.dataset.image_base', ImageBaseDataset=ImageBaseDataset)
    _stub_module(monkeypatch, 'vlmeval.dataset.utils', repo / 'vlmeval/dataset/utils')
    _stub_module(monkeypatch, 'vlmeval.dataset.utils.judge_cache')
    _stub_module(monkeypatch, 'vlmeval.dataset.utils.judge_util')
    functional = types.SimpleNamespace(resize=lambda img, size: img.resize((size[1], size[0])))
    _stub_module(monkeypatch, 'torchvision', transforms=types.SimpleNamespace(functional=functional))
    _stub_module(monkeypatch, 'torchvision.transforms', functional=functional)

    names = ['mmlongbenchdoc', 'dude', 'slidevqa']
    for name in names:
        monkeypatch.delitem(sys.modules, f'vlmeval.dataset.{name}', raising=False)
    mods = {name: importlib.import_module(f'vlmeval.dataset.{name}') for name in names}
    # Avoid downloading the font used to label pages.
    monkeypatch.setattr(mods['mmlongbenchdoc'], 'get_font', lambda: ImageFont.load_default())
    return {'DUDE': mods['dude'].DUDE, 'SLIDEVQA': mods['slidevqa'].SlideVQA}


def _make_dataset(cls, img_root):
    # Bypass __init__ (which loads the TSV) and set what dump_image needs,
    # using the XComposer2d5 settings (concat_num=1, column_num=-1).
    ds = cls.__new__(cls)
    ds.img_root = str(img_root)
    ds.max_pages = 120
    ds.concat_num, ds.column_num = 1, -1
    ds.is_api = False
    return ds


def _make_pages(img_root, num_pages):
    names = [f'doc_{i}.png' for i in range(num_pages)]
    for name in names:
        Image.new('RGB', (20, 30), 'white').save(img_root / name)
    return pd.Series({'index': 0, 'doc_id': 'doc', 'image_path': names, 'image': names})


@pytest.mark.parametrize('dataset', ['DUDE', 'SLIDEVQA'])
@pytest.mark.parametrize('num_pages, num_composites', [(5, 1), (20, 1), (21, 2), (41, 3), (120, 6)])
def test_every_composite_image_is_returned(doc_datasets, tmp_path, dataset, num_pages, num_composites):
    ds = _make_dataset(doc_datasets[dataset], tmp_path)
    paths = ds.dump_image(_make_pages(tmp_path, num_pages))

    assert len(paths) == num_composites
    assert len(set(paths)) == num_composites
    assert all(os.path.exists(p) for p in paths)
