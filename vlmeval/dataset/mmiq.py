"""MM-IQ, https://huggingface.co/datasets/huanqia/MM-IQ (Apache-2.0).

2,710 abstract visual reasoning puzzles in 8 reasoning patterns. The question and the four options
(A-D) are drawn in the image; the text is one instruction. Prompt and scoring follow the authors'
evaluation code (https://github.com/AceCHQ/MMIQ, Apache-2.0, commit 8356c3e):
``mmiq/utils/data_utils.py`` (the prompt is the ``question`` field alone),
``mmiq/utils/eval_utils.py`` (answer extraction) and ``mmiq/main_parse_and_eval.py`` (accuracy).
No LLM judge is needed.
"""

import os
import re
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load
from vlmeval.smp.status_report import flatten_summary_metrics, is_number
from .image_base import ImageBaseDataset

# Order used by the authors' evaluation script.
REASONING_PATTERN = [
    'Temporal Movement', '2D-Geometry', '3D-Geometry', 'Logical Operation', 'Mathematical',
    'Spatial Relationship', 'Visual Instruction', 'Concrete Object',
]

# Copied from mmiq/utils/eval_utils.py (extract_choice), including its order.
ANSWER_PREFIXES = [
    'The best answer is',
    'The correct answer is',
    'correct answer is',
    'The answer is',
    'The answer',
    'answer is',
    'The best option is',
    'best option is',
    'The correct option is',
    'correct option is',
    'Best answer:',
    'Best option:',
    'best answer:',
    'best option:',
    'question mark is option ',
    'Thus, the correct answer is option ',
    'Hence, the answer is option ',
    'So, the answer is option ',
    'Thus, the answer is option ',
    'Therefore, the answer is option ',
    'So, the correct answer is option ',
    'Hence, the correct answer is option ',
    'Therefore, the most appropriate answer to fill in the question mark is option ',
    'The different pattern is',
]


def extract_choice(response):
    """Same steps as extract_choice in the authors' eval_utils.py."""
    response = response.strip()
    boxed_match = re.search(r'\\boxed\{([A-E])\}', response)
    if boxed_match:
        return boxed_match.group(1)
    s2 = ''
    for answer_prefix in ANSWER_PREFIXES:
        if answer_prefix in response:
            s2 = response.split(answer_prefix)[-1].strip()
            response = s2

    if s2:
        matches = re.search(r'\b[A-E]\b', response)
        if matches is None:
            return ''
        return matches.group(0)
    if len(response.split()) > 10 and not re.search(r'\b[A-E]\b', response):
        return ''
    # Match a single choice A-E, from the last line to the first.
    for line in response.split('\n')[::-1]:
        matches = re.search(r'\b[A-E]\b', line)
        if matches is not None:
            return matches.group(0)
    return ''


def parse_multi_choice_response(response):
    """parse_multi_choice_response in eval_utils.py: 'Z' when no letter is found."""
    candidate = extract_choice(response)
    return candidate if len(candidate) else 'Z'


class MMIQ(ImageBaseDataset):
    """2,710 multiple-choice IQ-test puzzles; the options are part of the image."""

    TYPE = 'MCQ'
    MODALITY = 'IMAGE'
    # Keep the authors' prompt (the question alone) instead of a model's own MCQ template.
    force_use_dataset_prompt = True
    PASS_K_HIT_COL = 'hit'
    REPO_ID = 'huanqia/MM-IQ'
    REVISION = 'b9aa2644445f2fd50d98f92f392a49b42a68c203'
    FILENAME = 'test-00000-of-00001.parquet'
    N_QUESTIONS = 2710
    DATASET_URL = {'MMIQ': ''}
    DATASET_MD5 = {'MMIQ': None}

    @classmethod
    def supported_datasets(cls):
        return ['MMIQ']

    def load_data(self, dataset):
        import pyarrow.parquet as pq

        self.img_root = str(Path(LMUDataRoot()) / 'images' / 'MMIQ')
        path = hf_hub_download(self.REPO_ID, self.FILENAME, repo_type='dataset',
                               revision=self.REVISION)
        table = pq.read_table(path)
        self.images = {}
        rows = []
        for record in table.to_pylist():
            index = int(record['data_id'])
            image = record['image']
            ext = os.path.splitext(image.get('path') or '')[1] or '.png'
            image_path = f'{index}{ext}'
            self.images[image_path] = image['bytes']
            rows.append({
                'index': index, 'question': record['question'], 'answer': record['answer'],
                'category': record['category'], 'image_path': image_path,
            })
        if len(rows) != self.N_QUESTIONS:
            raise ValueError(f'MMIQ: expected {self.N_QUESTIONS} questions, found {len(rows)}')
        return pd.DataFrame(rows).sort_values('index').reset_index(drop=True)

    def dump_image(self, line):
        # Write the original image bytes, so the model sees the released file unchanged.
        path = Path(self.img_root) / line['image_path']
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f'{path.stem}.{os.getpid()}.tmp')
            tmp.write_bytes(self.images[line['image_path']])
            tmp.replace(path)
        return [str(path)]

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        return [dict(type='image', value=self.dump_image(line)[0]),
                dict(type='text', value=line['question'])]

    def evaluate(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        data['pred'] = [parse_multi_choice_response(str(p)) for p in data['prediction']]
        data['hit'] = [str(p) == str(a) for p, a in zip(data['pred'], data['answer'])]
        dump(data, get_intermediate_file_path(eval_file, '_results'))

        rows = [{'Category': 'Overall', 'N': len(data), 'Accuracy': 100 * data['hit'].mean()}]
        for name in REASONING_PATTERN:
            group = data[data['category'] == name]
            if len(group):
                rows.append({'Category': name, 'N': len(group),
                             'Accuracy': 100 * group['hit'].mean()})
        result = pd.DataFrame(rows)
        dump(result, get_intermediate_file_path(eval_file, '_acc', 'csv'))
        return result

    @classmethod
    def report_primary_metric(cls, metrics):
        if isinstance(metrics, pd.DataFrame):
            metrics = flatten_summary_metrics(metrics)
        key = 'Category=Overall|Accuracy'
        if isinstance(metrics, dict) and is_number(metrics.get(key)):
            return {key: float(metrics[key])}
        return super().report_primary_metric(metrics)
