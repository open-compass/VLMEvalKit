"""IllusionVQA-Comprehension, https://huggingface.co/datasets/csebuetnlp/illusionVQA-Comprehension
(CC-BY-NC-SA-4.0), from "IllusionVQA: A Challenging Optical Illusion Dataset for Vision Language
Models" (COLM 2024).

435 multiple-choice questions (2 to 8 options) on optical illusions and hard-to-read scenes, in
12 main categories. The prompt and scoring follow the authors' zero-shot setting in
https://github.com/csebuetnlp/IllusionVQA (commit 9e1c2b8,
``inference_code/closed_source_api/GPT_inference.ipynb``): the options are lettered ``a.``,
``b.``, ..., one per line, the message is [instruction, ``Image 1: {question}\\n{options}``,
image, ``Answer 1: ``], and a reply is correct when its first character, lowercased, is the
letter of the right option. No LLM judge is needed.
The notebook also resizes each image to at most 512 px before sending it; here the released image
is sent as is and the model's own preprocessing applies.
"""

import ast
import os
import string
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load
from vlmeval.smp.status_report import flatten_summary_metrics, is_number
from .image_base import ImageBaseDataset

INSTRUCTION = (
    "You'll be given an image, an instruction and some options. You have to select the correct "
    "one. Do not explain your reasoning. Answer with only the letter which corresponds to the "
    "correct option. Do not repeat the entire answer."
)

# Categories of the paper's results table, in its order. The release has 5 more small
# categories (counting, perspective, angle constancy, occlusion, repeating pattern; 19 questions),
# which the table reports together as Miscellaneous.
CATEGORIES = [
    'impossible object', 'real-scene', 'size', 'hidden', 'deceptive design', 'angle illusion',
    'color', 'edited-scene', 'upside-down', 'positive-negative space', 'circle-spiral',
]
MISCELLANEOUS = 'miscellaneous'


def construct_mcq(options, correct_option):
    """construct_mcq in the authors' notebook: 'a. ...\\nb. ...' and the right letter."""
    letters = string.ascii_lowercase
    lines = [f'{letters[i]}. {option}' for i, option in enumerate(options)]
    correct = next(letters[i] for i, option in enumerate(options) if option == correct_option)
    return '\n'.join(lines), correct


def official_pred(response):
    """The notebook keeps the first character of the stripped reply, lowercased."""
    response = '' if response is None else str(response).strip()
    return response[0].lower() if response else ''


class IllusionVQA(ImageBaseDataset):
    """IllusionVQA-Comprehension test split (435 questions), zero-shot."""

    TYPE = 'MCQ'
    MODALITY = 'IMAGE'
    # Keep the authors' prompt instead of a model's own multiple-choice template.
    force_use_dataset_prompt = True
    PASS_K_HIT_COL = 'hit'
    REPO_ID = 'csebuetnlp/illusionVQA-Comprehension'
    REVISION = '07e12764029d968a78a78e13928fb370066de706'
    FILENAME = 'data/test-00000-of-00001.parquet'
    N_QUESTIONS = 435
    DATASET_URL = {'IllusionVQA': ''}
    DATASET_MD5 = {'IllusionVQA': None}

    @classmethod
    def supported_datasets(cls):
        return ['IllusionVQA']

    def load_data(self, dataset):
        import pyarrow.parquet as pq

        self.img_root = str(Path(LMUDataRoot()) / 'images' / 'IllusionVQA')
        path = hf_hub_download(self.REPO_ID, self.FILENAME, repo_type='dataset',
                               revision=self.REVISION)
        self.images = {}
        rows = []
        for index, record in enumerate(pq.read_table(path).to_pylist()):
            options = record['options']
            if isinstance(options, str):
                options = ast.literal_eval(options)
            mcq, letter = construct_mcq(options, record['answer'])
            ext = os.path.splitext(record['image'].get('path') or '')[1] or '.jpg'
            image_path = f'{index}{ext}'
            self.images[image_path] = record['image']['bytes']
            rows.append({
                'index': index, 'question': record['question'], 'mcq': mcq, 'answer': letter,
                'answer_text': record['answer'], 'category': record['category'],
                'id': record['id'], 'image_path': image_path,
            })
        if len(rows) != self.N_QUESTIONS:
            raise ValueError(
                f'IllusionVQA: expected {self.N_QUESTIONS} questions, found {len(rows)}')
        return pd.DataFrame(rows)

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
        return [
            dict(type='text', value=INSTRUCTION),
            dict(type='text', value=f"Image 1: {line['question']}\n{line['mcq']}"),
            dict(type='image', value=self.dump_image(line)[0]),
            dict(type='text', value='Answer 1: '),
        ]

    def evaluate(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        data['pred'] = [official_pred(p) if not pd.isna(p) else '' for p in data['prediction']]
        data['hit'] = [p == str(a) for p, a in zip(data['pred'], data['answer'])]
        dump(data, get_intermediate_file_path(eval_file, '_results'))

        rows = [{'Category': 'Overall', 'N': len(data), 'Accuracy': 100 * data['hit'].mean()}]
        table_category = [c if c in CATEGORIES else MISCELLANEOUS for c in data['category']]
        for name in CATEGORIES + [MISCELLANEOUS]:
            group = data[[c == name for c in table_category]]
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
