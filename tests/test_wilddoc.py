import pandas as pd
import pytest

from vlmeval.dataset import image_vqa


def test_wilddoc_interleaved_subsets(monkeypatch):
    rows = []
    for variant in range(4):
        for task, answer, prediction in [
            ('DocVQA-doc', 'red', 'red'),
            ('TableVQA-vtabfact', '1', 'Answer: true'),
            ('ChartQA-chart', 100, 101 if variant else 120),
            ('TableVQA-vwtq', 'cat', 'cat'),
            ('TableVQA-vwtq_syn', 'cat', 'cat'),
            ('TableVQA-fintabnetqa', '30', '30'),
        ]:
            rows.append(dict(index=f'{task}-{variant}-0', answer=answer, prediction=prediction))

    class InlinePool:

        def __init__(self, processes):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def map(self, func, items):
            return list(map(func, items))

    data = pd.DataFrame(rows).assign(question='ignored')
    original = data.copy()
    monkeypatch.setattr(image_vqa.mp, 'Pool', InlinePool)
    monkeypatch.setattr(image_vqa, 'load', lambda _: data)
    monkeypatch.setattr(image_vqa, 'dump', lambda *args: None)
    monkeypatch.setattr(image_vqa, 'get_intermediate_file_path', lambda *args: 'acc.csv')
    dataset = object.__new__(image_vqa.WildDocBenchmark)
    scores = dataset.evaluate('predictions.tsv').set_index(['Task', 'Metric'])['Score']
    assert scores['DocVQA', 'Overall'] == 100
    assert scores['TableVQA', 'Consistency'] == 100
    assert scores['ChartQA', 'Overall'] == 75
    assert scores['ChartQA', 'Consistency'] == 0
    assert scores['WildDoc', 'Overall'] == pytest.approx(275 / 3)
    assert scores['WildDoc', 'Consistency'] == pytest.approx(200 / 3)
    pd.testing.assert_frame_equal(data, original)

    data.loc[0, 'index'] = 'Unknown-type-0-0'
    with pytest.raises(ValueError, match='Unknown benchmark name Unknown'):
        dataset.evaluate('predictions.tsv')
