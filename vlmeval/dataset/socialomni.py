"""SocialOmni arXiv v3. See docs/en/SocialOmni.md for the official runner and media layout."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import portalocker

from vlmeval.smp import INFER_FAIL_MSG, LMUDataRoot, dump, load_prediction_file
from .video_base import VideoBaseDataset


def _official(action, payload):
    # The official scripts import top-level modules named client and evaluate.
    # Keep those imports out of VLMEvalKit and its model workers.
    script = Path(__file__).parent / 'utils' / 'socialomni.py'
    result = subprocess.run(
        [sys.executable, '-I', str(script), action],
        input=json.dumps(payload), stdout=subprocess.PIPE, text=True, check=True)
    return json.loads(result.stdout)


class SocialOmni(VideoBaseDataset):
    TYPE = 'VQA'

    @classmethod
    def supported_datasets(cls):
        return ['SocialOmni']

    def __init__(self, dataset='SocialOmni', fps=2):
        super().__init__(dataset=dataset, fps=fps)

    def prepare_dataset(self, dataset):
        root = Path(LMUDataRoot()) / dataset
        root.mkdir(parents=True, exist_ok=True)
        limit = int(os.environ.get('SOCIALOMNI_LIMIT', 0))
        if limit < 0:
            raise ValueError('SOCIALOMNI_LIMIT must be non-negative')
        rows = _official('annotations', limit)
        tsv = str(root / f'{dataset}-{limit}.tsv')
        with portalocker.Lock(tsv + '.lock'):
            dump(pd.DataFrame(rows), tsv + '.tmp.tsv')
            os.replace(tsv + '.tmp.tsv', tsv)
        return {'root': str(root), 'data_file': tsv}

    def build_prompt(self, idx, video_llm=False):
        if not video_llm:
            raise ValueError('SocialOmni requires a video model with audio enabled, not sampled images')
        row = self[idx]
        # When and How use the same prefix, possibly on different ranks.
        with portalocker.Lock(os.path.join(self.data_root, os.path.basename(row['video']) + '.lock'), timeout=600):
            clip = _official('clip', [self.data_root, row['task'], row['video'], float(row['cutoff'])])
        return [dict(type='video', value=clip), dict(type='text', value=row['question'])]

    def evaluate(self, eval_file, **judge_kwargs):
        if any(judge_kwargs.get(k) for k in ('model', 'api_base', 'key')):
            raise ValueError('Configure the standard three-judge panel via SOCIALOMNI_JUDGES')
        predictions = load_prediction_file(eval_file).set_index('index', verify_integrity=True)
        expected = self.data.set_index('index')
        if set(predictions.index) != set(expected.index):
            raise ValueError('Prediction IDs differ from the selected SocialOmni split')
        predictions = predictions.loc[expected.index]
        for key in ('task', 'sample_id', 'question'):
            if not predictions[key].astype(str).equals(expected[key].astype(str)):
                raise ValueError(f'Stale SocialOmni predictions: {key} mismatch')
        texts = predictions['prediction'].fillna('').astype(str)
        if any(INFER_FAIL_MSG in text for text in texts):
            raise ValueError('Resolve inference failures before judging SocialOmni')
        rows = expected[['task', 'sample_id', 'answer']].assign(text=texts).to_dict('records')
        out = Path(eval_file).with_suffix('')
        metrics = _official('score', [str(out) + '_judges', rows])
        dump(metrics, str(out) + '_score.json')
        return metrics
