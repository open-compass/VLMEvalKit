"""Polaris-Bench: visual reasoning under changes of coordinate system.

Data: https://huggingface.co/datasets/google/polaris-bench (CC BY 4.0)
Scorer: https://github.com/google-deepmind/polaris-bench (Apache 2.0)
"""

import os
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from huggingface_hub import hf_hub_download

from vlmeval.smp import dump, get_intermediate_file_path, load
from vlmeval.smp.file import INFER_FAIL_MSG, load_prediction_file
from .image_base import ImageBaseDataset


class PolarisBench(ImageBaseDataset):
    """5,300 Cartesian/Polar pairs and 200 additional word-search layouts."""

    TYPE = 'VQA'
    force_use_dataset_prompt = True
    PASS_K_HIT_COL = 'hit'
    PASS_K_DETAIL_FORMAT = 'tsv'
    REPO_ID = 'google/polaris-bench'
    REVISION = '8f1aa0dd2e271f6ce2d84098116a7e327d41b2cd'

    @classmethod
    def supported_datasets(cls):
        return ['PolarisBench']

    def _download(self, filename):
        return hf_hub_download(self.REPO_ID, filename, repo_type='dataset', revision=self.REVISION)

    def load_data(self, dataset):
        records = load(self._download('polaris_bench.json'))
        data = pd.DataFrame(records).rename(columns={'index': 'instance'})
        # The official index is shared by layouts, and can also repeat across tasks.
        data['index'] = data['task'] + '::' + data['instance'] + '::' + data['question_type']
        if not data['index'].is_unique:
            raise ValueError('Duplicate Polaris-Bench task, instance and question type')

        # The inherited prompt builder uses absolute image paths verbatim.
        root = Path(self.img_root) / self.REVISION
        paths = [root / Path(name).name for name in data['image_path']]
        missing = [(name, path) for name, path in zip(data['image_path'], paths) if not path.is_file()]
        if missing:
            root.mkdir(parents=True, exist_ok=True)
            with ZipFile(self._download('images.zip')) as images:
                for name, path in missing:
                    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
                    tmp.write_bytes(images.read(name))
                    tmp.replace(path)
        data['image_path'] = [str(p) for p in paths]
        return data

    def evaluate(self, eval_file, **judge_kwargs):
        try:
            from evaluation.evaluate import Evaluator, match_answer
        except ImportError as exc:
            raise ImportError('PolarisBench needs the official scorer. Install with '
                              'pip install git+https://github.com/google-deepmind/polaris-bench.git'
                              '@42cfe4a2e21325dabdc4efa2f4168b29cffb42e1') from exc

        predictions = load_prediction_file(eval_file).set_index('index', verify_integrity=True)['prediction']
        if not predictions.index.isin(self.data['index']).all():
            raise ValueError('Unknown Polaris-Bench prediction index')

        # Use the benchmark references, even when a prediction file is reordered or incomplete.
        details = self.data.copy()
        details['prediction'] = details['index'].map(predictions)
        answers = {}
        for key, value in zip(details['index'], details['prediction']):
            # JSON may store a coordinate answer as an array. Keep it intact for the scorer.
            if isinstance(value, (list, tuple)):
                text = str(value) if value else ''
            else:
                text = str(value) if pd.api.types.is_scalar(value) and not pd.isna(value) else ''
            answers[key] = text if text.strip() and INFER_FAIL_MSG not in text else None
        details['missing'] = [answers[key] is None for key in details['index']]
        details['hit'] = [match_answer(answers[key], ref) for key, ref in zip(details['index'], details['answer'])]
        dump(details, get_intermediate_file_path(eval_file, '_results', 'tsv'))

        references = self.data[['task', 'instance', 'question_type', 'answer']].rename(columns={'instance': 'index'})
        report = Evaluator(references.to_dict('records')).evaluate(answers)
        dump(report, get_intermediate_file_path(eval_file, '_rating', 'json'))

        # Only Cartesian and Polar form pairs. Hexagonal and Octagonal count in Overall.
        hits = details.pivot(index=['task', 'instance'], columns='question_type', values='hit')
        pairs = hits.reindex(columns=['cartesian', 'polar']).dropna()
        summary = report['summary']
        metrics = {
            'Overall': summary['overall_accuracy_percent'],
            **{
                name.title(): row['accuracy_percent']
                for name, row in report['by_question_type'].items()
            },
            'Cartesian - Polar': summary['cartesian_to_polar_drop'],
            'Pairs': len(pairs),
            'Both correct (%)': round(100 * pairs.all(axis=1).mean(), 2) if len(pairs) else None,
            'Missing': int(details['missing'].sum()),
        }
        dump(pd.DataFrame([metrics]), get_intermediate_file_path(eval_file, '_acc'))
        return metrics
