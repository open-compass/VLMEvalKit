"""VQA-RAD: radiology visual question answering (Lau et al., Scientific Data 2018).

Test split of the original release (https://osf.io/89kps/, CC0): 451 questions on
203 CT, MRI and X-ray images, 272 closed and 179 open. The TSV keeps the original
answer type (`category`), organ and question type of every question.

Scoring is deterministic, as usually reported for VQA-RAD:
- closed questions: accuracy (a yes/no answer may be followed by an explanation)
- open questions: exact match, and recall of the reference tokens in the prediction
"""

import string

import numpy as np
import pandas as pd

from ..smp import d2df, dump, get_intermediate_file_path, load
from .image_base import ImageBaseDataset

_ARTICLES = {'a', 'an', 'the'}
_YES_NO = ('yes', 'no')


def normalize_answer(text):
    text = str(text).lower().replace('\n', ' ')
    text = text.translate(str.maketrans({c: ' ' for c in string.punctuation}))
    words = [w for w in text.split() if w not in _ARTICLES]
    return ' '.join(words)


def score_closed(prediction, answer):
    pred, gt = normalize_answer(prediction), normalize_answer(answer)
    if pred == gt:
        return 1.0
    # "Yes, the liver is enlarged." answers a yes/no question with yes
    if gt in _YES_NO and pred.split()[:1] == [gt]:
        return 1.0
    return 0.0


def score_open(prediction, answer):
    pred, gt = normalize_answer(prediction), normalize_answer(answer)
    exact = float(pred == gt)
    gt_tokens = gt.split()
    if not gt_tokens:
        return exact, exact
    pred_tokens = set(pred.split())
    recall = sum(t in pred_tokens for t in gt_tokens) / len(gt_tokens)
    return exact, recall


class VQA_RAD(ImageBaseDataset):
    TYPE = 'VQA'

    DATASET_URL = {
        'VQA_RAD': 'https://huggingface.co/datasets/Devjyoti01/VQA-RAD-VLMEvalKit/resolve/main/VQA_RAD.tsv',
    }
    DATASET_MD5 = {
        'VQA_RAD': 'be9e67226408fef160aadaf66d10f49a',
    }

    def build_prompt(self, line):
        msgs = super().build_prompt(line)
        assert msgs[-1]['type'] == 'text'
        msgs[-1]['value'] += '\nAnswer the question using a single word or phrase.'
        return msgs

    def evaluate(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        assert 'answer' in data and 'prediction' in data and 'category' in data
        data['prediction'] = ['' if pd.isna(x) else str(x) for x in data['prediction']]
        data['answer'] = [str(x) for x in data['answer']]

        closed = data['category'].str.lower() == 'closed'
        hit, recall = [], []
        for is_closed, pred, gt in zip(closed, data['prediction'], data['answer']):
            if is_closed:
                h = score_closed(pred, gt)
                hit.append(h)
                recall.append(h)
            else:
                h, r = score_open(pred, gt)
                hit.append(h)
                recall.append(r)
        data['hit'] = hit
        data['recall'] = recall
        dump(data, get_intermediate_file_path(eval_file, '_results'))

        def pct(values):
            return float(np.mean(values) * 100) if len(values) else float('nan')

        ret = {
            'Overall': pct(data['hit']),
            'Closed': pct(data.loc[closed, 'hit']),
            'Open': pct(data.loc[~closed, 'hit']),
            'Open (recall)': pct(data.loc[~closed, 'recall']),
        }
        if 'image_organ' in data:
            for organ in sorted(set(data['image_organ'])):
                ret[f'Overall ({organ})'] = pct(data.loc[data['image_organ'] == organ, 'hit'])
        ret = d2df(ret).round(2)
        dump(ret, get_intermediate_file_path(eval_file, '_acc'))
        return ret
