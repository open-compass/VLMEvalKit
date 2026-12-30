"""Exercise CG-Bench judging and checkpointing without downloading videos."""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest


@pytest.fixture(scope='module')
def cgbench():
    # Skip the model and dataset registries, keeping the real scoring and cache helpers.
    root = Path(__file__).resolve().parents[1]
    with patch.dict(sys.modules):
        for name in ('vlmeval', 'vlmeval.dataset', 'vlmeval.dataset.utils'):
            package = ModuleType(name)
            package.__path__ = [str(root.joinpath(*name.split('.')))]
            sys.modules[name] = package
        sys.modules['vlmeval.dataset.utils'].build_judge = None
        from vlmeval.dataset import cgbench
        yield cgbench


@pytest.mark.parametrize('dataset', ['CGBench_OpenEnded_Mini', 'CGBench_OpenEnded'], ids=['mini', 'full'])
@pytest.mark.parametrize('stage', [1, 2], ids=['text', 'visual'])
@pytest.mark.parametrize('resume', [False, True], ids=['fresh', 'resume'])
def test_judge_keys(cgbench, tmp_path, monkeypatch, dataset, stage, resume):
    rows = pd.DataFrame({'qid': [3, 1, 2], 'question': ['East', 'West', 'North']})
    rows = rows.assign(answer='a',
                       prediction='b',
                       video='v',
                       clue_intervals='[[0, 1]]',
                       duration=60,
                       domain='Driving',
                       sub_category='Scene Perception')
    path = str(tmp_path / 'pred.xlsx')
    cgbench.dump(rows, path)
    first = str(tmp_path / 'pred_step_1.pkl')
    second = str(tmp_path / 'pred_step_2.pkl')
    if stage == 2:
        # Force every row into visual judging to isolate the second cache.
        cgbench.dump(dict.fromkeys(rows.qid, '2'), first)
    if resume:
        if stage == 1:
            cgbench.dump({1: '1'}, first)
        else:
            cgbench.dump({1: '0'}, second)

    text, visual = [], []

    def generate(prompt):
        is_visual = isinstance(prompt, list)
        question = (prompt[0] if is_visual else prompt).splitlines()[0].removeprefix('Question: ')
        if is_visual:
            visual.append(question)
            return '1' if question == 'East' else '0'
        text.append(question)
        return {'East': '2', 'West': '1', 'North': '0'}[question]

    monkeypatch.setenv('LMUData', str(tmp_path))
    monkeypatch.setenv('PRED_FORMAT', 'xlsx')
    monkeypatch.setattr(cgbench, 'build_judge', lambda **kwargs: SimpleNamespace(generate=generate))
    monkeypatch.setattr(cgbench, 'save_clue_video_frames', lambda *a, **kw: ([], [], 1))
    cls = getattr(cgbench, dataset)
    bench = cls.__new__(cls)
    bench.data_root = str(tmp_path)
    rating = bench.evaluate(path, nproc=1)

    pending = ['East', 'North'] if resume else ['East', 'West', 'North']
    scores = cgbench.load(str(tmp_path / 'pred_score.xlsx')).set_index('qid')['score']
    if stage == 1:
        assert text == pending
        assert visual == ['East']
        assert cgbench.load(first) == {3: '2', 1: '1', 2: '0'}
        assert cgbench.load(second) == {3: '1'}
        assert scores.loc[rows.qid].tolist() == [1, 1, 0]
        assert rating['overall'] == 0.6667
    else:
        assert text == []
        assert visual == pending
        assert cgbench.load(second) == {3: '1', 1: '0', 2: '0'}
        assert scores.loc[rows.qid].tolist() == [1, 0, 0]
        assert rating['overall'] == 0.3333
