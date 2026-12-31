"""PhD: A ChatGPT-Prompted Visual hallucination Evaluation Dataset (CVPR 2025 Highlight).

Paper: https://arxiv.org/abs/2403.11116, data: https://huggingface.co/datasets/AIMClab-RUC/PhD

Yes/no questions in four modes (`l2-category`): base asks the question alone; sec and icc put a
specious or an incorrect context, and PhD's instruction to follow the image, in front of it
(already part of `question`); ccs asks about counter-common-sense images. There are five tasks
(`category`): object, attribute, positional, counting and sentiment. The PhD Index of one mode-task
cell is the harmonic mean of the recall on its yes-questions and on its no-questions, where an
answer counts as no unless it is read as yes. As in the paper, a mode, a task or the whole benchmark
is scored by the plain mean over its cells.
"""
import numpy as np
import pandas as pd

from vlmeval.smp import dump, get_intermediate_file_path, load
from vlmeval.smp.status_report import is_number, to_number
from .image_yorn import ImageYORNDataset

MODES = ['base', 'sec', 'icc', 'ccs']
TASKS = ['object', 'attribute', 'positional', 'counting', 'sentiment']


def phd_index(cell):
    # As in the paper's evaluation, an answer that is neither yes nor no counts as no. Always giving the
    # same answer still scores 0.
    yes, no = cell['answer'] == 'Yes', cell['answer'] == 'No'
    if not yes.any() or not no.any():
        return np.nan  # a cell this release does not have; means skip it
    r_yes = np.mean(cell.loc[yes, 'extracted'] == 'Yes')
    r_no = np.mean(cell.loc[no, 'extracted'] != 'Yes')
    return 0.0 if r_yes + r_no == 0 else 200 * r_yes * r_no / (r_yes + r_no)


def _mean(values):
    values = [v for v in values if not np.isnan(v)]
    return float(np.mean(values)) if values else np.nan


def phd_rating(data):
    cells = {
        (m, t): phd_index(data[(data['l2-category'] == m) & (data['category'] == t)])
        for m in MODES
        for t in TASKS
    }
    rows = []
    for split, modes in [('Overall', MODES)] + [(m, [m]) for m in MODES]:
        row = {'split': split, 'Overall': _mean([cells[m, t] for m in modes for t in TASKS])}
        row.update({t: _mean([cells[m, t] for m in modes]) for t in TASKS})
        rows.append(row)
    return pd.DataFrame(rows)


class PhD(ImageYORNDataset):

    DATASET_URL = {'PhD': 'https://huggingface.co/datasets/AIMClab-RUC/PhD/resolve/main/vlmevalkit/PhD.tsv'}
    DATASET_MD5 = {'PhD': '4b418f7f79e2fd6e9a1ea40697fbfc10'}

    def evaluate(self, eval_file, **judge_kwargs):
        # The parent reads each prediction as Yes / No / Unknown (asking the judge, if one is set,
        # about the rest) into the `extracted` column of the _auxmatch file; only scoring is PhD's.
        super().evaluate(eval_file, **judge_kwargs)
        score = phd_rating(load(get_intermediate_file_path(eval_file, '_auxmatch')))
        dump(score, get_intermediate_file_path(eval_file, '_score', 'csv'))
        return score

    @classmethod
    def report_primary_metric(cls, metrics):
        value = (metrics or {}).get('split=Overall|Overall')
        if is_number(value):
            return {'Overall': to_number(value)}
        return super().report_primary_metric(metrics)
