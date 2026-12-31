import json
from pathlib import Path

import pandas as pd
import pytest

from vlmeval.dataset.tabmwp import TabMWP
from vlmeval.smp import dump, get_intermediate_file_path, load


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    monkeypatch.setenv('LMUData', str(tmp_path))
    root = tmp_path / 'images' / 'TabMWP'
    root.mkdir(parents=True)
    items = {
        '23':
        dict(question='How much?',
             unit='$',
             choices=None,
             answer='1,200.50',
             ques_type='free_text',
             ans_type='decimal_number',
             grade=6,
             table='hidden cell',
             solution='hidden solution'),
        '55':
        dict(question='Who won?',
             unit=None,
             choices=['Ada', 'Pat', 'Jo'],
             answer='Pat',
             ques_type='multi_choice',
             ans_type='extractive_text',
             grade=7),
        '70':
        dict(question='What fraction?',
             unit=None,
             choices=[],
             answer='1/3',
             ques_type='free_text',
             ans_type='decimal_number',
             grade=8),
    }
    (root / 'problems_test.json').write_text(json.dumps(items))
    return TabMWP('TabMWP')


def test_table_image_and_question_only(dataset):
    with pytest.raises(FileNotFoundError, match='23.png'):
        dataset.build_prompt(0)
    tables = Path(dataset.img_root) / 'tables'
    tables.mkdir()
    for pid in (23, 55):
        (tables / f'{pid}.png').touch()
    image, text = dataset.build_prompt(0)
    assert image == dict(type='image', value=str(tables / '23.png'))
    assert '(Unit: $)' in text['value']
    assert 'hidden' not in text['value'] and '1,200.50' not in text['value']
    choices = dataset.build_prompt(dataset.data.iloc[1])[1]['value']
    assert '(A) Ada\n(B) Pat\n(C) Jo' in choices


@pytest.mark.parametrize('ext', ['xlsx', 'json'])
def test_scores_use_source_ids_and_official_groups(dataset, tmp_path, monkeypatch, ext):
    monkeypatch.setenv('PRED_FORMAT', ext)
    path = str(tmp_path / f'answers.{ext}')
    predictions = pd.DataFrame({
        'index': [70, 55, 23],
        'prediction': ['0.334', 'The answer is (B).', '$1,200.5'],
    })
    dump(predictions, path)
    scores = dataset.evaluate(path).iloc[0]
    assert scores['Overall'] == pytest.approx(200 / 3)
    assert scores['free_text'] == scores['decimal_number'] == scores['grade_7_8'] == 50
    assert scores['multi_choice'] == scores['extractive_text'] == scores['grade_1_6'] == 100
    detail = pd.DataFrame(load(get_intermediate_file_path(path, '_results')))
    assert detail.set_index('index')['hit'].to_dict() == {70: False, 55: True, 23: True}


@pytest.mark.parametrize('prediction, expected', [
    ('0.3333', True),
    ('2/6', True),
    (r'$\frac{1}{3}$', True),
    ('0.3', False),
    ('1/0', False),
    ('1/3 or 1/2', False),
    ('', False),
])
def test_numeric_answers(dataset, prediction, expected):
    row = dataset[2]
    row['prediction'] = prediction
    assert TabMWP._correct(row) is expected


def test_currency_in_math_delimiters():
    row = dict(choices=[], unit='$', answer='255')
    assert TabMWP._correct(dict(row, prediction='$255.00$'))
    assert not TabMWP._correct(dict(row, prediction='$255.01$'))


@pytest.mark.parametrize('prediction, expected', [
    ('B', True),
    ('(b)', True),
    ('PAT', True),
    ('The answer is (B) Pat.', True),
    ('(b) PAT', True),
    ('(B) Ada', False),
    ('(A) Pat', False),
    ('(Z) Pat', False),
    ('(B) Pat or Jo', False),
    ('A or B', False),
    ('Z', False),
    (None, False),
])
def test_choice_answers(dataset, prediction, expected):
    row = dataset[1]
    row['prediction'] = prediction
    assert TabMWP._correct(row) is expected


def test_choice_text_preserves_time_punctuation():
    row = dict(choices=['7:25 P.M.', '4:35 P.M.'], answer='7:25 P.M.')
    assert TabMWP._correct(dict(row, prediction='(A) 7:25 P.M.'))


def test_reject_duplicate_predictions(dataset, tmp_path):
    path = tmp_path / 'answers.tsv'
    pd.DataFrame({'index': [55, 55], 'prediction': ['A', 'B']}).to_csv(path, sep='\t', index=False)
    with pytest.raises(ValueError, match='unique problem IDs'):
        dataset.evaluate(str(path))


def test_percentage_request_and_percentage_in_context(tmp_path, monkeypatch):
    monkeypatch.setenv('LMUData', str(tmp_path))
    root = tmp_path / 'images' / 'TabMWP'
    root.mkdir(parents=True)
    common = dict(unit=None, choices=None, ques_type='free_text', ans_type='decimal_number', grade=7)
    (root / 'problems_test.json').write_text(
        json.dumps({
            '1': dict(common, question='What percentage of students took the bus?', answer='19.4%'),
            '2': dict(common, question='What is the probability that a book is 25% off?', answer='1/5'),
        }))
    data = TabMWP('TabMWP')
    assert 'including the % sign' in data[0]['question']
    assert 'number or fraction' in data[1]['question']
    assert TabMWP._correct(dict(data[0], prediction='19.4%'))
    assert not TabMWP._correct(dict(data[0], prediction='19.4'))
