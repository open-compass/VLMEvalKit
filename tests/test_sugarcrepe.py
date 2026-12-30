import json
from pathlib import Path

import pandas as pd
import pytest

from vlmeval.dataset.sugarcrepe import SugarCrepe
from vlmeval.smp import dump, md5


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    monkeypatch.setenv('LMUData', str(tmp_path))
    root = tmp_path / 'SugarCrepe'
    root.mkdir()
    path = root / 'swap_obj.json'
    path.write_text(
        json.dumps({
            '0': {
                'filename': 'one.jpg',
                'caption': 'cat on mat',
                'negative_caption': 'mat on cat'
            },
            '9': {
                'filename': 'two.jpg',
                'caption': 'man on horse',
                'negative_caption': 'horse on man'
            },
        }))
    monkeypatch.setattr(SugarCrepe, 'SPLITS', {'swap_obj': md5(str(path))})
    return SugarCrepe('SugarCrepe')


def test_caption_orders_and_source_ids(dataset):
    with pytest.raises(FileNotFoundError, match='COCO 2017'):
        dataset.build_prompt(0)
    image = Path(dataset.img_root) / 'one.jpg'
    image.parent.mkdir(parents=True, exist_ok=True)
    image.touch()
    first, second = dataset.build_prompt(0), dataset.build_prompt(dataset.data.iloc[1])
    assert first[0] == second[0] == dict(type='image', value=str(image))
    assert '(1) cat on mat\n (2) mat on cat' in first[1]['value']
    assert '(1) mat on cat\n (2) cat on mat' in second[1]['value']
    assert dataset.data['pair_id'].tolist() == ['swap_obj_0', 'swap_obj_0', 'swap_obj_9', 'swap_obj_9']


@pytest.mark.parametrize('ext', ['tsv', 'json'])
def test_scores_follow_indices_and_include_ambiguous_answers(dataset, tmp_path, monkeypatch, ext):
    monkeypatch.setenv('PRED_FORMAT', ext)
    path = str(tmp_path / f'predictions.{ext}')
    predictions = pd.DataFrame({
        'index': [3, 0, 1, 2],
        'prediction': ['(1) or (2)', '(1)', 'Output (2).', '1'],
    })
    dump(predictions, path)
    result = dataset.evaluate(path).set_index('Category')
    for category in ['Overall', 'swap_obj']:
        assert result.loc[category].to_dict() == {
            'Pairs': 2,
            'PositiveFirst': 100,
            'NegativeFirst': 50,
            'Overall': 75,
            'BothCorrect': 50,
        }


def test_incomplete_pair(dataset, tmp_path):
    path = tmp_path / 'incomplete.tsv'
    pd.DataFrame({'index': [0, 1, 2], 'prediction': [1, 2, 1]}).to_csv(path, sep='\t', index=False)
    with pytest.raises(ValueError, match='both caption orders'):
        dataset.evaluate(str(path))


def test_duplicate_index(dataset, tmp_path):
    path = tmp_path / 'duplicate.tsv'
    pd.DataFrame({'index': [0, 0], 'prediction': [1, 2]}).to_csv(path, sep='\t', index=False)
    with pytest.raises(ValueError, match='Duplicate'):
        dataset.evaluate(str(path))
