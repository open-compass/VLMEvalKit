"""MedDoc-Proofread-Bench, a paired document fidelity test."""
import pandas as pd

from vlmeval.smp import dump, get_intermediate_file_path, load
from .image_base import ImageBaseDataset
from .meddoc_score import score


class MedDocProofread(ImageBaseDataset):
    TYPE = 'VQA'
    force_use_dataset_prompt = True
    DATASET_URL = {
        'MedDoc-Proofread-Bench':
        'https://github.com/JackybigW/MedDoc-Proofread-Bench/releases/download/v0.2.0/MedDoc-Proofread-Bench.tsv'
    }
    DATASET_MD5 = {'MedDoc-Proofread-Bench': '51307185105ad72033948a433e94766f'}
    PASS_K_HIT_COL = 'hit'
    PASS_K_DETAIL_FORMAT = 'csv'

    def __init__(self, dataset='MedDoc-Proofread-Bench', **kwargs):
        super().__init__(dataset=dataset, **kwargs)

    def build_prompt(self, line):
        # The full instruction lives in question, also for models with custom prompts.
        return super().build_prompt(line)

    def evaluate(self, eval_file, **judge_kwargs):
        eval_file = str(eval_file)
        data = pd.DataFrame(load(eval_file))
        refs = self.data[['index', 'pair', 'answer', 'ocr']].to_dict('records')
        metrics, details = score(refs, data[['index', 'prediction']].to_dict('records'))
        dump(pd.DataFrame(details), get_intermediate_file_path(eval_file, '_results', 'csv'))
        dump(metrics, get_intermediate_file_path(eval_file, '_score', 'json'))
        return metrics
