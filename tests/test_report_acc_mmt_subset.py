import pandas as pd
import pytest

from vlmeval.dataset.utils.multiple_choice import MMT_abbrs, report_acc_MMT


def test_mmt_subset_preserves_splits_and_scores():
    data = pd.DataFrame({
        'split': ['dev', 'test', 'dev'],
        'category': ['scene_text', 'scene_text', 'count_objects'],
        'l2-category': ['ocr', 'ocr', 'counting'],
        'hit': [1, 0, 1],
    })
    report = report_acc_MMT(data).set_index('split')
    assert set(report.index) == {'dev', 'test', 'ALL'}
    assert list(report.columns) == ['Overall', 'OCR', 'Count', 'count_objects', 'scene_text']
    assert report.at['ALL', 'Overall'] == pytest.approx(2 / 3)
    assert report.at['ALL', 'OCR'] == 0.5
    assert report.at['dev', 'Count'] == 1
    assert pd.isna(report.at['test', 'Count'])


def test_mmt_without_ability_labels():
    report = report_acc_MMT(pd.DataFrame({'category': ['a', 'a'], 'hit': [0, 1]}))
    assert report.to_dict('list') == {'split': ['none', 'ALL'], 'Overall': [0.5, 0.5], 'a': [0.5, 0.5]}


@pytest.mark.parametrize('size', [1, len(MMT_abbrs) - 1, len(MMT_abbrs)])
def test_mmt_preserves_ability_order(size):
    abilities = list(MMT_abbrs)[:size]
    data = pd.DataFrame({
        'category': [f'task_{name}' for name in reversed(abilities)],
        'l2-category': abilities[::-1],
        'hit': [1] * size,
    })
    report = report_acc_MMT(data)
    assert report['split'].tolist() == ['none', 'ALL']
    assert list(report.columns[2:2 + size]) == [MMT_abbrs[name] for name in abilities]
    assert len(report.columns) == 2 + 2 * size
