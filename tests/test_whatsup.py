import json
from pathlib import Path

import pandas as pd
import pytest

from vlmeval.dataset.whatsup import WhatsUp
from vlmeval.smp import dump, get_intermediate_file_path, is_prediction_complete, load
from vlmeval.smp.status_report import flatten_summary_metrics


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    monkeypatch.setenv('LMUData', str(tmp_path))
    root = tmp_path / 'images' / 'WhatsUp'
    root.mkdir(parents=True)
    for folder, relations, subjects in [
        ('controlled_images', ['under', 'left_of', 'on', 'right_of'], ['cat', 'dog']),
        ('controlled_clevr', ['in-front_of', 'behind', 'left_of', 'right_of'], ['cat']),
    ]:
        items = []
        for subject in subjects:
            captions = [f'A {subject} {r} a box' for r in relations]
            for i, relation in enumerate(relations):
                items.append({
                    'image_path': f'data/{folder}/{subject}_{relation}_box.jpeg',
                    'caption_options': captions[i:] + captions[:i],
                })
        (root / f'{folder}_dataset.json').write_text(json.dumps(items))
    return WhatsUp('WhatsUp')


def test_orders_and_prompt(dataset):
    for _, group in dataset.data.groupby(['category', 'object_pair']):
        assert sorted(group['answer']) == list('ABCD')
        assert len(group[list('ABCD')].drop_duplicates()) == 1
        for _, row in group.iterrows():
            assert row['relation'] in row[row['answer']]
    with pytest.raises(FileNotFoundError, match='Extract both'):
        dataset.build_prompt(0)
    image = Path(dataset.data.iloc[0]['image_path'])
    image.parent.mkdir()
    image.touch()
    messages = dataset.build_prompt(0)
    assert messages[0] == dict(type='image', value=str(image))
    assert all(f'{key}. {dataset.data.iloc[0][key]}' in messages[1]['value'] for key in 'ABCD')


@pytest.mark.parametrize('ext', ['tsv', 'json'])
def test_opposite_pairs_sets_and_macro_average(dataset, tmp_path, monkeypatch, ext):
    monkeypatch.setenv('PRED_FORMAT', ext)
    frame = dataset.data[['index', 'answer']].rename(columns={'answer': 'prediction'})
    frame.loc[1, 'prediction'] = dataset.data.iloc[1][frame.at[1, 'prediction']]
    # Two wrong views on the same axis in the first group.
    frame.loc[2, 'prediction'] = 'A or B'
    frame.loc[0, 'prediction'] = None
    frame.loc[3, 'prediction'] = f"({frame.at[3, 'prediction']})."
    frame.loc[8:, 'prediction'] = 'unknown'
    path = str(tmp_path / f'eval.{ext}')
    dump(frame.iloc[::-1], path)
    scores = dataset.evaluate(path).set_index('Category')
    assert scores.loc['A'].to_dict() == {'Overall': 75, 'Pair': 75, 'Set': 50}
    assert scores.loc['B'].eq(0).all()
    assert scores.loc['Overall'].to_dict() == {'Overall': 37.5, 'Pair': 37.5, 'Set': 25}
    metrics = flatten_summary_metrics(scores.reset_index())
    assert dataset.report_primary_metric(metrics) == {'Overall': 37.5}
    details = pd.DataFrame(load(get_intermediate_file_path(path, '_results')))
    assert details['hit'].sum() == 6


def test_copied_option_must_match_displayed_caption(dataset):
    row = dataset.data.iloc[0].to_dict()
    letter = row['answer']
    other = next(key for key in 'ABCD' if key != letter)
    caption = row[letter]
    for text in [f'{letter}. {caption}', f'Answer: {letter}. {caption.lower()}.']:
        assert WhatsUp._choice(dict(row, prediction=text)) == letter
    assert WhatsUp._choice(dict(row, prediction=f'{other}. {row[other]}')) == other
    for text in [f'{letter}. {row[other]}', f'{other}. {caption}', f'{letter}. {caption[:-3]}']:
        assert WhatsUp._choice(dict(row, prediction=text)) is None


def test_fixed_letter_baseline(dataset, tmp_path):
    path = str(tmp_path / 'eval.tsv')
    dataset.data[['index']].assign(prediction='A').to_csv(path, sep='\t', index=False)
    scores = dataset.evaluate(path)
    assert scores['Overall'].eq(25).all()
    assert scores[['Pair', 'Set']].eq(0).all().all()


@pytest.mark.parametrize('indices', [[0, 1, 2], [0, 1, 2, 2], [0, 1, 2, 8]])
def test_incomplete_or_duplicate_views(dataset, tmp_path, indices):
    path = str(tmp_path / 'eval.tsv')
    dataset.data.iloc[indices][['index']].assign(prediction='A').to_csv(path, sep='\t', index=False)
    with pytest.raises(ValueError, match='unique indices|four views'):
        dataset.evaluate(path)


def test_reordering_annotations_keeps_cached_predictions_aligned(dataset, tmp_path):
    cached = str(tmp_path / 'gold.xlsx')
    gold = dataset.data[['index', 'answer']].rename(columns={'answer': 'prediction'})
    gold.to_excel(cached, index=False)
    assert load(cached)['index'].tolist() == gold['index'].tolist()
    for path in Path(dataset.img_root).glob('*_dataset.json'):
        path.write_text(json.dumps(json.loads(path.read_text())[::-1]))

    reordered = WhatsUp('WhatsUp')
    assert is_prediction_complete(cached, reordered.data['index'])
    assert reordered.evaluate(cached)[['Overall', 'Pair', 'Set']].eq(100).all().all()


def test_legacy_row_numbers_cannot_be_reused(dataset, tmp_path):
    path = str(tmp_path / 'old.tsv')
    pd.DataFrame({'index': range(len(dataset)), 'prediction': 'A'}).to_csv(path, sep='\t', index=False)
    assert not is_prediction_complete(path, dataset.data['index'])
    with pytest.raises(ValueError, match='index'):
        dataset.evaluate(path)


def test_duplicate_source_image(dataset):
    path = Path(dataset.img_root) / 'controlled_images_dataset.json'
    rows = json.loads(path.read_text())
    path.write_text(json.dumps(rows + rows[:1]))
    with pytest.raises(ValueError, match='Duplicate'):
        WhatsUp('WhatsUp')
