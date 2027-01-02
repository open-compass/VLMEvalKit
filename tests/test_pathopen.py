"""CPU-only regression tests for PathOPEN loader, prompt and scoring."""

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
    for name, path in [('vlmeval', repo / 'vlmeval'), ('vlmeval.dataset', repo / 'vlmeval/dataset')]:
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
    smp.get_intermediate_file_path = lambda f, suffix, fmt: str(Path(f).with_name(Path(f).stem + suffix + '.' + fmt))
    monkeypatch.setitem(sys.modules, 'vlmeval.smp', smp)
    base = types.ModuleType('vlmeval.dataset.image_base')

    class ImageBaseDataset:

        def dump_image(self, row):
            return [row['image_path']]

    base.ImageBaseDataset = ImageBaseDataset
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset.image_base', base)
    monkeypatch.delitem(sys.modules, 'vlmeval.dataset.pathopen', raising=False)
    yield importlib.import_module('vlmeval.dataset.pathopen')
    sys.modules.pop('vlmeval.dataset.pathopen', None)


OPTIONS = ['Alpha', 'Beta', 'Gamma', 'Delta', 'Epsilon']


@pytest.mark.parametrize('response, expected', [
    ('A', 'A'),
    ('b', 'B'),
    ('(C)', 'C'),
    ('D.', 'D'),
    ('E)', 'E'),
    ('**B**', 'B'),
    ('The answer is C.', 'C'),
    ('Answer: D', 'D'),
    ('final answer: E', 'E'),
    ('option A', 'A'),
    ('Choice B', 'B'),
    ('\\boxed{C}', 'C'),
    ('<think>Maybe D</think>B', 'B'),
    ('Beta', 'B'),
    ('beta.', 'B'),
    ('B. Beta', 'B'),
    ('(C) Gamma', 'C'),
    ('D: Delta', 'D'),
    ('B. Gamma', None),
    ('A or B', None),
    ('The answer is A or B', None),
    ('not B', None),
    ('A tumor is visible', None),
    ('I cannot choose', None),
    ('F', None),
    ('', None),
    (' ', None),
    (None, None),
    (float('nan'), None),
    ('Alpha and Beta', None),
    ('B) wrong text', None),
])
def test_mcq_parse(module, response, expected):
    assert module.parse_mcq(response, OPTIONS) == expected


@pytest.mark.parametrize('response, expected', [
    ('yes', 'Yes'),
    ('NO.', 'No'),
    ('**Yes**', 'Yes'),
    ('Answer: no', 'No'),
    ('The answer is yes.', 'Yes'),
    ('<think>yes?</think>No', 'No'),
    ('Yes and no', None),
    ('Not yes', None),
    ('No evidence', None),
    ('maybe', None),
    ('', None),
    (None, None),
    (float('nan'), None),
])
def test_yn_parse(module, response, expected):
    assert module.parse_yn(response) == expected


def specimen():
    handle = io.BytesIO()
    Image.new('RGB', (12, 10), 'blue').save(handle, format='JPEG')
    return {
        'image': {
            'bytes': handle.getvalue()
        },
        'image_id': 'img_pathopen_12_01',
        'original_filename': 'img_pathopen_12_01_orig.jpg',
        'case_id': 12,
        'organ': 'Organ',
        'magnification': '40x',
        'categorization': 'Category',
        'mcq': {
            'question': 'Which option?',
            'options': OPTIONS,
            'answer_key': 'Option 3'
        },
        'closed_ended': {
            'question': 'Is the answer yes?',
            'answer': 'Yes'
        },
    }


def test_row_and_shuffle(module, tmp_path):
    record = specimen()
    standard = module.make_row(record, tmp_path / 'fake.jpg', 'mcq')
    shuffled = module.make_row(record, tmp_path / 'fake.jpg', 'mcq', shuffle_seed=1)
    assert standard['answer'] == 'C'
    assert shuffled[shuffled['answer']] == standard[standard['answer']] == 'Gamma'
    assert [shuffled[k] for k in 'ABCDE'] != [standard[k] for k in 'ABCDE']
    assert shuffled == module.make_row(record, tmp_path / 'fake.jpg', 'mcq', shuffle_seed=1)
    assert module.make_row(record, tmp_path / 'fake.jpg', 'yn')['answer'] == 'Yes'


@pytest.mark.parametrize('bad_key', ['Option 0', 'Option 6', 'C', '', 'Option 33'])
def test_invalid_gold(module, tmp_path, bad_key):
    record = specimen()
    record['mcq']['answer_key'] = bad_key
    with pytest.raises(ValueError):
        module.make_row(record, tmp_path / 'fake.jpg', 'mcq')


def test_exact_bytes_cache_and_repair(module, tmp_path):
    record = specimen()
    out = module.write_image(record, tmp_path)
    assert out.read_bytes() == record['image']['bytes']
    out.write_bytes(b'corrupt')
    assert module.write_image(record, tmp_path).read_bytes() == record['image']['bytes']


def test_reject_unsafe_source_filename(module, tmp_path):
    record = specimen()
    record['original_filename'] = '../external.jpg'
    with pytest.raises(ValueError):
        module.write_image(record, tmp_path)


def test_prompt_does_not_include_metadata_or_answer(module, tmp_path):
    record = specimen()
    row = module.make_row(record, tmp_path / 'fake.jpg', 'mcq')
    dataset = module.PathOPENMCQ()
    prompt = dataset.build_prompt(row)
    assert prompt[0]['type'] == 'image'
    assert 'C. Gamma' in prompt[1]['value']
    assert 'Category' not in prompt[1]['value']
    assert 'Option 3' not in prompt[1]['value']
    yn = module.PathOPENYesNo().build_prompt(module.make_row(record, tmp_path / 'fake.jpg', 'yn'))
    assert yn[1]['value'].endswith('Answer only Yes or No.')


def test_mcq_evaluate_counts_unparsed_as_misses(module, tmp_path):
    rows = []
    for i, response in enumerate(['C', 'Gamma', 'A or C', 'D']):
        row = module.make_row(specimen(), tmp_path / 'fake.jpg', 'mcq')
        row.update(index=i, prediction=response)
        rows.append(row)
    path = tmp_path / 'pred.csv'
    pd.DataFrame(rows).to_csv(path, index=False)
    result = module.PathOPENMCQ.evaluate(str(path))
    assert result['Overall'] == 50.0
    assert result['ParseRate'] == 75.0
    assert result['AboveChance'] == 30.0
    assert result['Organ:Organ'] == 50.0
    assert list(pd.read_csv(tmp_path / 'pred_results.csv')['hit']) == [1, 1, 0, 0]


def test_yn_evaluate(module, tmp_path):
    rows = [
        dict(answer='Yes', prediction='yes'),
        dict(answer='No', prediction='No.'),
        dict(answer='No', prediction='Maybe')
    ]
    path = tmp_path / 'yn.csv'
    pd.DataFrame(rows).to_csv(path, index=False)
    result = module.PathOPENYesNo.evaluate(str(path))
    assert result['Overall'] == pytest.approx(200 / 3)
    assert result['ParseRate'] == pytest.approx(200 / 3)
    assert 'AboveChance' not in result


def test_registration(module):
    init = (Path(__file__).resolve().parents[1] / 'vlmeval/dataset/__init__.py').read_text()
    assert 'from .pathopen import PathOPENMCQ, PathOPENYesNo' in init
    assert 'PathOPENMCQ, PathOPENYesNo,' in init
    assert set(module.PathOPENMCQ.DATASET_URL) == {'PathOPEN_MCQ', 'PathOPEN_MCQ_Shuffle1'}
    assert set(module.PathOPENYesNo.DATASET_URL) == {'PathOPEN_YN'}


@pytest.mark.skipif(not os.getenv('PATHOPEN_PARQUET'), reason='set PATHOPEN_PARQUET to pinned originals.parquet')
def test_real_originals(module, tmp_path):
    source = os.environ['PATHOPEN_PARQUET']
    image_root = tmp_path / 'images'
    raw = module.load_originals(source, image_root, 'mcq')
    shuffle = module.load_originals(source, image_root, 'mcq', shuffle_seed=1)
    yn = module.load_originals(source, image_root, 'yn')
    assert len(raw) == len(shuffle) == len(yn) == 229
    assert raw['case_id'].nunique() == 155
    assert raw['index'].tolist() == shuffle['index'].tolist() == yn['index'].tolist()
    assert all(raw.iloc[i][raw.iloc[i]['answer']] == shuffle.iloc[i][shuffle.iloc[i]['answer']] for i in range(229))
    assert sum(raw['answer'] == 'A') == 86
    assert len(list(image_root.glob('*'))) == 229
    for data, cls, name in [(raw, module.PathOPENMCQ, 'raw'), (shuffle, module.PathOPENMCQ, 'shuffle'),
                            (yn, module.PathOPENYesNo, 'yn')]:
        data['prediction'] = data['answer']
        path = tmp_path / (name + '.csv')
        data.to_csv(path, index=False)
        assert cls.evaluate(str(path))['Overall'] == 100.0
        data['prediction'] = 'unparseable!'
        data.to_csv(path, index=False)
        assert cls.evaluate(str(path))['Overall'] == 0.0
