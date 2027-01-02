"""CPU-only regression tests for Bio-VQA loader, prompt and scoring."""

import importlib
import io
import json
import os
import sys
import types
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image


@pytest.fixture
def module(monkeypatch, tmp_path):
    # Match the existing OCRMetaReasoning test's lightweight package boundary.
    # No GPU/model imports, API services or HF downloads in these unit tests.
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
    monkeypatch.delitem(sys.modules, 'vlmeval.dataset.biovqa', raising=False)
    yield importlib.import_module('vlmeval.dataset.biovqa')
    sys.modules.pop('vlmeval.dataset.biovqa', None)


@pytest.mark.parametrize('raw, parsed', [
    ('right', 'right'),
    ('TOP LEFT', 'top-left'),
    ('bottom-right.', 'bottom-right'),
    ('**left**', 'left'),
    ('not right', ''),
    ('right or left', ''),
    ('No answer', ''),
    ('', ''),
    (None, ''),
    ('top-right bottom', ''),
])
def test_direction(module, raw, parsed):
    assert module.parse_answer(raw, 'Relative_Position') == parsed


@pytest.mark.parametrize('raw, parsed', [
    ('a00000032929', 'A00000032929'),
    ('A00000032929', 'A00000032929'),
    (' A00000032929 ', 'A00000032929'),
    ('A0000003292', ''),
    ('A000000329290', ''),
    ('A00000032929 or A00000023123', ''),
    ('The answer is A00000032929', ''),
    ('', ''),
    (float('nan'), ''),
])
def test_ocr(module, raw, parsed):
    assert module.parse_answer(raw, 'OCR') == parsed


def test_position_metrics(module):
    data = pd.DataFrame({
        'answer': ['right', 'left', 'top-right', 'bottom'],
        'prediction': ['right', 'right', 'top', 'garbage']
    })
    rows, metrics = module.score_predictions(data, 'Relative_Position')
    assert rows.hit.tolist() == [1, 0, 0, 0]
    assert rows.angular_error.tolist() == [0, 180, 45, 180]
    assert metrics['Overall'] == 25
    assert metrics['ParseRate'] == 75
    assert metrics['MeanAngularErrorAll'] == 101.25
    assert metrics['Within45All'] == 50
    assert metrics['BalancedAccuracy'] == 25
    assert metrics['LiftOverMajority'] == 0


def test_ocr_metrics(module):
    data = pd.DataFrame({
        'answer': ['A00000032929', 'A00000033585'],
        'prediction': ['A00000032928', 'invalid']
    })
    rows, score = module.score_predictions(data, 'OCR')
    assert rows.hit.tolist() == [0, 0]
    assert score['ParseRate'] == 50
    assert score['SuffixExact'] == 0
    assert score['SuffixCharAccuracy'] == pytest.approx(100 * 5 / 12)
    assert score['CharAccuracy'] == pytest.approx(100 * 11 / 24)
    assert score['CER'] == pytest.approx(100 * 13 / 24)


def test_empty_and_bad_gold(module):
    with pytest.raises(ValueError):
        module.score_predictions(pd.DataFrame(), 'OCR')
    with pytest.raises(ValueError):
        module.score_predictions(
            pd.DataFrame({
                'answer': ['unknown'],
                'prediction': ['unknown']
            }), 'OCR')


def test_source_hash(module, tmp_path):
    import hashlib
    file = tmp_path / 'sample'
    file.write_bytes(b'hello')
    module.verify_hash(file, hashlib.sha256(b'hello').hexdigest())
    with pytest.raises(ValueError, match='checksum mismatch'):
        module.verify_hash(file, '0' * 64)


@pytest.mark.parametrize('dataset', ['BioVQA_RelativePosition', 'BioVQA_OCR'])
def test_full_release(module, dataset, tmp_path):
    if not os.getenv('BIOVQA_SOURCE_DIR'):
        pytest.skip('Set BIOVQA_SOURCE_DIR to test the complete pinned release')
    root = Path(os.environ['BIOVQA_SOURCE_DIR'])
    kind, count, csv_hash, zip_hash = module.SPECS[dataset]
    csv_path, archive = root / f'C3_{kind}.csv', root / f'C3_{kind}_000.zip'
    module.verify_hash(csv_path, csv_hash)
    module.verify_hash(archive, zip_hash)
    data = module.load_subset(csv_path, archive, tmp_path / dataset, dataset)
    assert len(data) == count
    assert data.index.size == data['index'].nunique() == count
    assert set(data.columns) == {'index', 'question', 'answer', 'image_path'}
    for row in data.to_dict('records'):
        assert Path(row['image_path']).is_file()
        if kind == 'OCR':
            assert row['answer'] not in Path(row['image_path']).name
    base = module.BioVQAOCR() if kind == 'OCR' else module.BioVQARelativePosition()
    msg = base.build_prompt(data.iloc[0])
    assert [m['type'] for m in msg] == ['image', 'text']
    assert msg[1]['value'] == data.question.iloc[0]
    for predictions, expected in [(data.answer, 100), (['unknown'] * count, 0)]:
        table = data.assign(prediction=predictions)
        scored, result = module.score_predictions(table, kind)
        assert result['Overall'] == expected
        assert result['ParseRate'] == expected
        assert scored.hit.sum() == count * expected / 100
    raw = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    assert raw.answer.str.lower().tolist() == data.answer.str.lower().tolist()
    if kind == 'OCR':
        assert os.path.commonprefix(data.answer.tolist()) == 'A00000'
        assert result['CER'] == 100
    else:
        assert set(data.answer.value_counts()) == {125}
        # Independent geometric audit: center-to-center angle, not the answer field.
        import math
        for row in raw.to_dict('records'):
            boxes = json.loads(row['boxes'])
            red, blue = boxes['red_target'], boxes['blue_target']
            dx = (red[0] + red[2] - blue[0] - blue[2]) / 2
            dy = (red[1] + red[3] - blue[1] - blue[3]) / 2
            direction = module.DIRECTIONS[round(math.degrees(math.atan2(dy, dx)) / 45) % 8]
            assert direction == row['answer']
        assert raw.source_image.nunique() == 208
        assert result['MajorityBaseline'] == 12.5


def test_registry():
    text = (Path(__file__).resolve().parents[1] / 'vlmeval/dataset/__init__.py').read_text()
    assert 'from .biovqa import BioVQAOCR, BioVQARelativePosition' in text
    assert 'VIALS, OCRMetaReasoning, BioVQAOCR, BioVQARelativePosition,' in text


@pytest.mark.parametrize('member, expected', [('source(1).jpg', True), ('../escape.jpg', False),
                                              ('one/two.jpg', False)])
def test_archive_member(module, tmp_path, monkeypatch, member, expected):
    import zipfile
    kind = 'OCR'
    dataset = 'BioVQA_OCR'
    monkeypatch.setitem(module.SPECS, dataset, (kind, 1, '', ''))
    handle = io.BytesIO()
    Image.new('RGB', (10, 10)).save(handle, format='JPEG')
    archive = tmp_path / 'C3_OCR_000.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr(member, handle.getvalue())
    csv_path = tmp_path / 'data.csv'
    pd.DataFrame([{
        'question': 'Read the code.',
        'answer': 'A00000032929',
        'image_zip': archive.name,
        'image_in_zip': member
    }]).to_csv(
        csv_path, index=False)
    if expected:
        data = module.load_subset(csv_path, archive, tmp_path / 'images', dataset)
        assert data.image_path.iloc[0].endswith('ocr-000000.jpg')
        assert Path(data.image_path.iloc[0]).read_bytes() == handle.getvalue()
        path = tmp_path / 'prediction.csv'
        data.assign(prediction=data.answer).to_csv(path, index=False)
        assert module.BioVQAOCR.evaluate(path)['Overall'] == 100
        assert (tmp_path / 'prediction_results.csv').is_file()
    else:
        with pytest.raises(ValueError, match='Unsafe'):
            module.load_subset(csv_path, archive, tmp_path / 'images', dataset)
