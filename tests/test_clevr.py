import json

import pandas as pd
import pytest

from vlmeval.dataset import build_dataset
from vlmeval.smp import dump, get_intermediate_file_path, load


def fixture_data(root, split):
    folder = 'CLEVR_v1.0' if split == 'val' else 'CLEVR_CoGenT_v1.0'
    path = root / folder / 'questions' / f'CLEVR_{split}_questions.json'
    path.parent.mkdir(parents=True)
    items = [(17, 'count', '2'), (3, 'equal_integer', 'yes'), (6, 'equal_color', 'no'),
             (4, 'exist', 'yes'), (12, 'query_shape', 'sphere'), (21, 'count', '0')]
    questions = [
        dict(question_index=idx, image_filename=f'CLEVR_{split}_000000.png', split=split,
             question=f'Question {idx}?', answer=answer, program=[{'function': 'count'}, {'function': op}])
        for idx, op, answer in items
    ]
    path.write_text(json.dumps({'questions': questions}))
    return root / folder / 'images' / split / f'CLEVR_{split}_000000.png'


@pytest.mark.parametrize('name,split', [('CLEVR_VAL', 'val'), ('CLEVR_CoGenT_VAL_A', 'valA'),
                                        ('CLEVR_CoGenT_VAL_B', 'valB')])
def test_prompt_uses_only_the_correct_scene_and_question(tmp_path, monkeypatch, name, split):
    monkeypatch.setenv('LMUData', str(tmp_path))
    image = fixture_data(tmp_path, split)
    dataset = build_dataset(name)
    with pytest.raises(FileNotFoundError, match=image.name):
        dataset.build_prompt(0)
    image.parent.mkdir(parents=True)
    image.touch()
    first, prompt = dataset.build_prompt(0)
    assert first == dict(type='image', value=str(image))
    assert prompt['value'].splitlines()[0] == 'Question 17?'
    assert 'count' not in prompt['value'] and '2' not in prompt['value']
    assert dataset.build_prompt(dataset.data.iloc[1])[0] == first


@pytest.mark.parametrize('ext', ['xlsx', 'json', 'tsv'])
def test_accuracy_uses_final_operation_and_question_id(tmp_path, monkeypatch, ext):
    monkeypatch.setenv('LMUData', str(tmp_path))
    monkeypatch.setenv('PRED_FORMAT', ext)
    fixture_data(tmp_path, 'val')
    dataset = build_dataset('CLEVR_VAL')
    path = str(tmp_path / f'pred.{ext}')
    rows = pd.DataFrame({
        'index': [21, 6, 17, 12, 3, 4],
        'prediction': ['0', 'not no', '12', ' SPHERE. ', 'Yes.', None],
        'answer': ['wrong'] * 6,
        'category': ['wrong'] * 6,
    })
    dump(rows, path)
    scores = dataset.evaluate(path).iloc[0].to_dict()
    assert scores == dict(Overall=50, compare_attribute=0, compare_integer=100,
                          count=50, exist=0, query_attribute=100)
    detail = pd.DataFrame(load(get_intermediate_file_path(path, '_results')))
    assert list(detail['index']) == list(rows['index'])
    assert list(detail['hit']) == [True, False, False, True, True, False]


@pytest.mark.parametrize('indices,split', [([3, 3], 'valA'), ([99], 'valA'), ([3], 'valB')])
def test_reject_misaligned_predictions(tmp_path, monkeypatch, indices, split):
    monkeypatch.setenv('LMUData', str(tmp_path))
    fixture_data(tmp_path, 'valA')
    dataset = build_dataset('CLEVR_CoGenT_VAL_A')
    path = str(tmp_path / 'pred.json')
    dump([dict(index=i, prediction='yes', split=split) for i in indices], path)
    with pytest.raises(ValueError):
        dataset.evaluate(path)
