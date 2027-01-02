"""CPU-only unit and optional full-release UniSTEM U2 tests."""

import importlib
import io
import json
import os
import sys
import types
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image


@pytest.fixture
def module(monkeypatch, tmp_path):
    repo = Path(__file__).resolve().parents[1]
    for name, path in [('vlmeval', repo / 'vlmeval'),
                       ('vlmeval.dataset', repo / 'vlmeval/dataset')]:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(path)]
        monkeypatch.setitem(sys.modules, name, pkg)
    smp = types.ModuleType('vlmeval.smp')
    smp.LMUDataRoot = lambda: str(tmp_path)
    smp.load = lambda p: pd.read_csv(p)

    def dump(data, p):
        if isinstance(data, pd.DataFrame):
            data.to_csv(p, index=False)
        else:
            Path(p).write_text(json.dumps(data))

    smp.dump = dump
    smp.get_intermediate_file_path = lambda f, suffix, fmt: str(
        Path(f).with_name(Path(f).stem + suffix + '.' + fmt))
    monkeypatch.setitem(sys.modules, 'vlmeval.smp', smp)
    base = types.ModuleType('vlmeval.dataset.image_base')

    class ImageBaseDataset:

        def dump_image(self, row):
            return [row['image_path']]

    base.ImageBaseDataset = ImageBaseDataset
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset.image_base', base)
    monkeypatch.delitem(sys.modules, 'vlmeval.dataset.unistem', raising=False)
    yield importlib.import_module('vlmeval.dataset.unistem')
    sys.modules.pop('vlmeval.dataset.unistem', None)


def gold():
    return dict(
        formula='Ca(CoAs)2',
        a=5.0,
        b=6.0,
        c=7.0,
        alpha=90.0,
        beta=100.0,
        gamma=90.0,
        z_orientation=[0, 0, 1])


@pytest.mark.parametrize('value, expected', [
    ('Ca(CoAs)2', {
        'Ca': 1,
        'Co': 2,
        'As': 2
    }),
    ('Fe3W3C', {
        'Fe': 3,
        'W': 3,
        'C': 1
    }),
    ('A(B(C2)3)2', {
        'A': 1,
        'B': 2,
        'C': 12
    }),
    ('Ca0', None),
    ('Ca()', None),
    ('Ca(Fe', None),
    ('Ca)Fe(', None),
    ('Ca Fe', None),
    ('', None),
    ('3Ca', None),
    ('Fe-2', None),
])
def test_formula(module, value, expected):
    assert module.formula_counts(value) == expected


@pytest.mark.parametrize('change', [
    {
        'a': True
    },
    {
        'b': 0
    },
    {
        'c': '7'
    },
    {
        'alpha': 180
    },
    {
        'beta': float('nan')
    },
    {
        'gamma': float('inf')
    },
    {
        'formula': 'Ca(As'
    },
    {
        'formula': 5
    },
    {
        'z_orientation': [0, 0, 0]
    },
    {
        'z_orientation': [1, 2]
    },
    {
        'z_orientation': [1, 2, 3.1]
    },
    {
        'z_orientation': [1, True, 3]
    },
    {
        'extra': 'answer'
    },
])
def test_invalid_structures(module, change):
    assert module.parse_structure(json.dumps(dict(gold(), **change))) is None


def test_json(module):
    value = json.dumps(gold())
    assert module.parse_structure(value) == gold()
    assert module.parse_structure('```json\n' + value + '\n```') == gold()
    assert module.parse_structure(value + value) is None
    assert module.parse_structure(value[:-1] + ', "a": 8}') is None
    assert module.parse_structure('answer: ' + value) is None
    assert module.parse_structure(value.replace('"a": 5.0, ', '')) is None


def test_metrics(module):
    reference = json.dumps(gold())
    changed = json.dumps(dict(gold(), formula='CaCo2As2', a=10., z_orientation=[0, 1, 0]))
    rows, result = module.score_predictions(
        pd.DataFrame({
            'answer': [reference] * 3,
            'prediction': [reference, changed, 'invalid']
        }))
    assert rows.hit.tolist() == [1, 0, 0]
    assert rows.element_set_hit.tolist() == [1, 1, 0]
    assert result['Overall'] == pytest.approx(100 / 3)
    assert result['JSONValidRate'] == pytest.approx(200 / 3)
    assert result['FormulaExactValid'] == 50
    assert result['LatticeMedianRelError:a'] == 0.5
    assert result['OrientationMedianAngleValid'] == 45
    assert module.angle([1, 0, 0], [-1, 0, 0]) == 180
    assert module.angle([1, 0, 0], [1, 0, 0, 0]) is None


def test_all_invalid(module):
    rows, result = module.score_predictions(
        pd.DataFrame({
            'answer': [json.dumps(gold())],
            'prediction': ['invalid']
        }))
    assert result['Overall'] == result['JSONValidRate'] == result['OrientationCoverage'] == 0
    assert 'LatticeMedianRelativeErrorValid' not in result
    assert rows.hit.tolist() == [0]


@pytest.mark.parametrize('member, valid', [('001/123_ABF.png', True), ('../leak.png', False),
                                           ('/outside.png', False)])
def test_archive(module, tmp_path, member, valid):
    stream = io.BytesIO()
    Image.new('RGB', (10, 10)).save(stream, format='PNG')
    archive = tmp_path / 'fixture.zip'
    rec = {
        'image': member,
        'gt_structure': json.dumps(gold()),
        'gt_formula': gold()['formula'],
        'gt_z_orientation': gold()['z_orientation'],
        'mode': 'ABF',
        'zone_axis': '001',
        'sample_id': '123',
        'prompt': '<image>\nPredict structure.'
    }
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('UniSTEM-bench/' + module.MANIFEST_SUFFIX, json.dumps([rec]))
        z.writestr('UniSTEM-bench/u2_structure/images/' + member, stream.getvalue())
    if valid:
        data = module.load_u2(archive, tmp_path / 'images', expected=1)
        assert Path(data.image_path.iloc[0]).read_bytes() == stream.getvalue()
        assert '123' not in Path(data.image_path.iloc[0]).name
        path = tmp_path / 'predictions.csv'
        data.assign(prediction=data.answer).to_csv(path, index=False)
        assert module.UniSTEMU2.evaluate(path)['Overall'] == 100
        assert (tmp_path / 'predictions_results.csv').is_file()
        prompt = module.UniSTEMU2().build_prompt(data.iloc[0])
        assert prompt[1]['value'] == 'Predict structure.'
    else:
        with pytest.raises(ValueError, match='Invalid image member'):
            module.load_u2(archive, tmp_path / 'images', expected=1)


def test_full_release(module, tmp_path):
    source = os.environ.get('UNISTEM_ARCHIVE')
    if not source:
        pytest.skip('Set UNISTEM_ARCHIVE to test all 4,392 official U2 images')
    module.verify_hash(source)
    data = module.load_u2(source, tmp_path / 'images')
    assert len(data) == data['index'].nunique() == 4392
    assert data.sample_id.nunique() == 777
    assert data['mode'].value_counts().to_dict() == {k: 1098 for k in module.MODES}
    assert len(set(data.image_path)) == 4392
    result = module.score_predictions(data.assign(prediction=data.answer))[1]
    assert result['Overall'] == result['JSONValidRate'] == result['ElementSetAccuracyAll'] == 100
    assert result['LatticeMedianRelativeErrorValid'] == 0
    assert result['OrientationMedianAngleValid'] < 0.00001
    result = module.score_predictions(data.assign(prediction='wrong'))[1]
    assert result['Overall'] == result['JSONValidRate'] == result['OrientationCoverage'] == 0
    with zipfile.ZipFile(source) as z:
        recs = json.loads(z.read('UniSTEM-bench/' + module.MANIFEST_SUFFIX))
        for row, item in zip(data.to_dict('records'), recs):
            assert json.loads(row['answer']) == json.loads(item['gt_structure'])
            assert row['question'] == item['prompt'][len('<image>\n'):]
            member = 'UniSTEM-bench/u2_structure/images/' + item['image']
            assert Path(row['image_path']).read_bytes() == z.read(member)


def test_registry():
    text = (Path(__file__).resolve().parents[1] / 'vlmeval/dataset/__init__.py').read_text()
    assert 'from .unistem import UniSTEMU2' in text
    assert 'VIALS, OCRMetaReasoning, UniSTEMU2,' in text
