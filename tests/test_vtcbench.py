"""Regression tests for VTCBench: Retrieval scoring (containsAll, reported per task) and data loading."""

import base64
import importlib
import io
import json
import sys
import types
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image as PILImage

TWO_VALUES = ['4075987', '5943250']


@pytest.fixture()
def image_vqa(monkeypatch):
    """Import vlmeval/dataset/image_vqa.py without importing every other dataset."""
    repo = Path(__file__).resolve().parents[1]
    for name in [m for m in sys.modules if m == 'vlmeval' or m.startswith('vlmeval.')]:
        monkeypatch.delitem(sys.modules, name)
    for name in ('vlmeval', 'vlmeval.dataset'):
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(repo / name.replace('.', '/'))]
        monkeypatch.setitem(sys.modules, name, pkg)
    yield importlib.import_module('vlmeval.dataset.image_vqa')
    for name in [m for m in sys.modules if m.startswith('vlmeval.')]:
        del sys.modules[name]


class FakeJudge:

    def working(self):
        return True

    def generate(self, prompt, **kwargs):
        return 'A'


def write_predictions(path):
    rows = [
        ('Retrieval', TWO_VALUES, 'The numbers are 4075987 and 5943250.'),
        ('Retrieval', TWO_VALUES, 'The number is 4075987.'),
        ('Retrieval', TWO_VALUES, 'I could not find it.'),
        ('Retrieval', ['9359865'], 'It is 9359865.'),
        ('Reasoning', ['Gary'], 'Veronica'),
        ('Memory', ['two'], 'two'),
    ]
    pd.DataFrame([
        dict(index=i, question='q', answer=json.dumps(a), category=c, prediction=p) for i, (c, a, p) in enumerate(rows)
    ]).to_excel(path, index=False)


@pytest.mark.parametrize('with_judge', [False, True])
def test_retrieval_needs_every_value(image_vqa, monkeypatch, tmp_path, with_judge):

    def build_judge(**kwargs):
        if not with_judge:
            raise RuntimeError('no judge configured')
        return FakeJudge()

    monkeypatch.setattr(image_vqa, 'build_judge', build_judge)
    eval_file = tmp_path / 'model_VTCBench.xlsx'
    write_predictions(eval_file)

    result = image_vqa.VTCBench.evaluate(str(eval_file), nproc=1)

    # Retrieval: 1 + 0.5 + 0 + 1 over four questions.
    assert result == pytest.approx({
        'Retrieval': 0.625,
        'Reasoning': 0.0,
        'Memory': 1.0,
        'Overall': 3.5 / 6,
    })


def test_loads_images_from_the_hub_repo(image_vqa, monkeypatch):
    datasets = pytest.importorskip('datasets')
    buf = io.BytesIO()
    PILImage.new('RGB', (64, 64), 'white').save(buf, format='JPEG')
    features = datasets.Features({
        'problem': datasets.Value('string'),
        'answers': datasets.Sequence(datasets.Value('string')),
        'images': datasets.Sequence(datasets.Image()),
    })
    row = dict(problem='q', answers=TWO_VALUES, images=[dict(bytes=buf.getvalue(), path=None)] * 2)
    paths = []

    def load_dataset(path, split, columns):
        paths.append(path)
        return datasets.Dataset.from_list([row], features=features)

    monkeypatch.setattr(datasets, 'load_dataset', load_dataset)
    data = image_vqa.VTCBench.load_data(object.__new__(image_vqa.VTCBench), 'VTCBench')

    assert set(paths) == {'MLLM-CL/VTCBench'}
    assert list(data['category']) == ['Retrieval', 'Reasoning', 'Memory']
    encoded = base64.b64encode(buf.getvalue()).decode()
    assert json.loads(data['image'].iloc[0]) == [encoded] * 2
