"""CLEVR and CLEVR-CoGenT v1.0 validation sets (Johnson et al., CVPR 2017)."""

from pathlib import Path

import pandas as pd

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load, load_prediction_file
from .image_base import ImageBaseDataset


def _question_type(operation):
    # Only the last operation determines the question type. For instance,
    # equal_integer compares two counts but is not a counting question.
    if operation in ('count', 'exist'):
        return operation
    if operation in ('equal_integer', 'less_than', 'greater_than'):
        return 'compare_integer'
    if operation.startswith('query_'):
        return 'query_attribute'
    if operation.startswith('equal_'):
        return 'compare_attribute'
    raise ValueError(f'Unknown CLEVR final operation: {operation}')


class CLEVR(ImageBaseDataset):
    """Use the original archives under LMUData, sharing each scene across its questions."""

    TYPE = 'VQA'
    force_use_dataset_prompt = True
    PASS_K_HIT_COL = 'hit'
    SPLITS = {
        'CLEVR_VAL': ('CLEVR_v1.0', 'val'),
        'CLEVR_CoGenT_VAL_A': ('CLEVR_CoGenT_v1.0', 'valA'),
        'CLEVR_CoGenT_VAL_B': ('CLEVR_CoGenT_v1.0', 'valB'),
    }

    @classmethod
    def supported_datasets(cls):
        return list(cls.SPLITS)

    def load_data(self, dataset):
        folder, split = self.SPLITS[dataset]
        root = Path(LMUDataRoot()) / folder
        path = root / 'questions' / f'CLEVR_{split}_questions.json'
        if not path.is_file():
            raise FileNotFoundError(f'Missing {path}. See docs/en/CLEVR.md for the official archive layout.')

        rows = []
        for item in load(str(path))['questions']:
            if item['split'] != split:
                raise ValueError(f'Expected CLEVR split {split}, got {item["split"]}')
            rows.append({
                'index': item['question_index'],
                'image_path': str(root / 'images' / split / item['image_filename']),
                'question': item['question'],
                'answer': str(item['answer']),
                'category': _question_type(item['program'][-1]['function']),
                'split': split,
            })
        data = pd.DataFrame(rows)
        if data.empty or not data['index'].is_unique:
            raise ValueError('Expected nonempty CLEVR annotations with unique question IDs.')
        return data

    def build_prompt(self, line):
        messages = super().build_prompt(line)
        if not Path(messages[0]['value']).is_file():
            raise FileNotFoundError(f"Missing {messages[0]['value']}. Extract the archive with images.")
        messages[-1]['value'] += '\nAnswer with a single word or integer, without punctuation.'
        return messages

    def evaluate(self, eval_file, **judge_kwargs):
        predictions = load_prediction_file(eval_file).copy()
        predictions['index'] = predictions['index'].astype(str)
        if predictions.empty or not predictions['index'].is_unique:
            raise ValueError('Expected nonempty CLEVR predictions with unique question IDs.')
        # The three splits reuse question IDs. Check the split when present,
        # and always read labels and question types from the original dataset.
        split = self.SPLITS[self.dataset_name][1]
        if 'split' in predictions and not predictions['split'].fillna('').eq(split).all():
            raise ValueError(f'Prediction split does not match {self.dataset_name}.')
        reference = self.data.set_index(self.data['index'].astype(str))
        if not predictions['index'].isin(reference.index).all():
            raise ValueError('Unknown CLEVR question ID.')
        data = reference.loc[predictions['index']].reset_index(drop=True)
        data['prediction'] = predictions['prediction'].to_numpy()
        # Generative models often produce "Yes." even for a one-word prompt.
        # Compare the whole response, never a number or word found inside it.
        normalized = data['prediction'].astype(str).str.strip().str.lower().str.removesuffix('.')
        data['hit'] = normalized.eq(data['answer'])

        scores = {'Overall': data['hit'].mean()}
        scores.update(data.groupby('category')['hit'].mean().to_dict())
        result = pd.DataFrame([scores]) * 100
        dump(data, get_intermediate_file_path(eval_file, '_results'))
        dump(result, get_intermediate_file_path(eval_file, '_acc', 'csv'))
        return result
