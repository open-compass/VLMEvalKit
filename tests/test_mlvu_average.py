"""MLVU M-Avg and G-Avg must be the mean of the per-task scores.

The official MLVU evaluation (evaluation/multiple_choice_evaluation/choice_bench.py in
JUNJIE99/MLVU) reports ``Avg = sum(task accuracies) / number of tasks``. Runs the real
``MLVU.evaluate`` with the heavy VLMEvalKit dependencies stubbed out.
"""
import importlib.util
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

MLVU_PY = Path(__file__).resolve().parents[1] / 'vlmeval' / 'dataset' / 'mlvu.py'

# Real MLVU dev task sizes; accuracies chosen so pooled and per-task means differ
SIZES = {'plotQA': 539, 'needle': 355, 'ego': 352, 'count': 206,
         'anomaly_reco': 200, 'topic_reasoning': 263, 'order': 259}
ACC = {'plotQA': 0.70, 'needle': 0.70, 'ego': 0.55, 'count': 0.30,
       'anomaly_reco': 0.65, 'topic_reasoning': 0.85, 'order': 0.40}
# Open-ended tasks: success is the summed rating, as in MLVU_OpenEnded
GEN = {'sub_scene': (20, 110.0), 'summary': (180, 360.0)}


def _per_task_result():
    rows = {k: {'success': round(ACC[k] * n), 'overall': n} for k, n in SIZES.items()}
    rows.update({k: {'success': s, 'overall': n} for k, (n, s) in GEN.items()})
    result = pd.DataFrame(rows).T.astype(float)
    result['acc'] = result['success'] / result['overall']
    return result


@pytest.fixture
def mlvu(monkeypatch, tmp_path):
    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    noop = lambda *a, **k: None  # noqa: E731
    module('vlmeval').__path__ = []
    module('vlmeval.smp', dump=noop, get_cache_path=noop, get_file_extension=noop, load=noop, md5=noop,
           modelscope_flag_set=noop, get_intermediate_file_path=lambda f, s, **k: str(tmp_path / f'out{s}.csv'))
    module('vlmeval.utils', track_progress_rich=noop)
    module('vlmeval.dataset').__path__ = []
    module('vlmeval.dataset.utils', DEBUG_MESSAGE='', build_judge=noop).__path__ = []
    module('vlmeval.dataset.utils.mlvu', MLVU_OpenEnded_extract=noop, MLVU_OpenEnded_generate=noop,
           check_ans_with_model=noop, get_dimension_rating=noop, system_prompt_sub_scene='', system_prompt_summary='')
    module('vlmeval.dataset.video_base', VideoBaseDataset=type('VideoBaseDataset', (), {}))

    class ConcatVideoDataset:
        def evaluate(self, eval_file, **judge_kwargs):
            return _per_task_result()

    module('vlmeval.dataset.video_concat_dataset', ConcatVideoDataset=ConcatVideoDataset)

    spec = importlib.util.spec_from_file_location('vlmeval.dataset.mlvu', MLVU_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    dataset = mod.MLVU.__new__(mod.MLVU)
    dataset.type_data_dict = {
        'M-Avg': ['plotQA', 'needle', 'ego', 'count', 'anomaly_reco', 'topic_reasoning', 'order'],
        'G-Avg': ['sub_scene', 'summary'],
    }
    return dataset


def test_m_avg_is_mean_of_task_accuracies(mlvu):
    result = mlvu.evaluate('pred.xlsx').set_index('task')
    expected = 100 * sum(round(ACC[k] * n) / n for k, n in SIZES.items()) / len(SIZES)
    assert result.loc['M-Avg', 'acc'] == pytest.approx(round(expected, 1))
    assert result.loc['M-Avg', 'overall'] == sum(SIZES.values())


def test_g_avg_is_mean_of_task_ratings(mlvu):
    result = mlvu.evaluate('pred.xlsx').set_index('task')
    expected = sum(s / n for n, s in GEN.values()) / len(GEN)
    assert result.loc['G-Avg', 'acc'] == pytest.approx(round(expected, 2))
