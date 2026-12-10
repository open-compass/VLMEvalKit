"""MMAD, https://github.com/jam-cc/MMAD: industrial anomaly detection questions, 1-shot setting.

Each question shows one normal image as a template, then the query image. The prompt, answer
parsing and scoring follow the official evaluation code (``evaluation/examples``).
Images are read from the official archives on the Hugging Face Hub. Only the archives for the
selected split are downloaded, and images already under ``LMUData/images/MMAD`` are reused.
"""

import json
import os
import re
import zipfile
from collections import defaultdict
from difflib import get_close_matches

import pandas as pd
from huggingface_hub import hf_hub_download

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load
from vlmeval.smp.status_report import flatten_summary_metrics, is_number
from .image_base import ImageBaseDataset

INSTRUCTION = """
You are an industrial inspector who checks products by images. You should judge whether there is a defect in the query image and answer the questions about it.
Answer with the option's letter from the given choices directly.
"""  # noqa: E501
ANSWER_HINT = "Answer with the option's letter from the given choices directly! "
TEMPLATE_HINT = 'Following is/are 1 image of normal sample, which can be used as a template to compare the image being queried.'  # noqa: E501
QUERY_HINT = 'Following is the query image: '
QUESTION_HINT = 'Following is the question list: '

SUBTASKS = [
    'Anomaly Detection', 'Defect Classification', 'Defect Localization', 'Defect Description',
    'Defect Analysis', 'Object Classification', 'Object Analysis',
]
# The paper reports seven subtasks; these two annotation types belong to Object Analysis.
MERGED_TYPES = {'Object Structure': 'Object Analysis', 'Object Details': 'Object Analysis'}
# DS-MVTec re-annotates MVTec-AD, so both are scored as one source.
MERGED_SOURCES = {'DS-MVTec': 'MVTec-AD'}


def source_of(path):
    source = path.split('/')[0]
    return MERGED_SOURCES.get(source, source)


def parse_answer(response, options):
    """Official rule: the last standalone letter, else the option closest to the response."""
    letters = re.findall(r'\b([A-E])\b', response)
    if letters:
        return letters[-1]
    closest = get_close_matches(response, options, n=1, cutoff=0.0) if response.strip() else []
    return chr(ord('A') + options.index(closest[0])) if closest else ''


def _mean(values):
    values = list(values)
    return sum(values) / len(values) if values else float('nan')


def _accuracy(rows):
    """Plain accuracy, except anomaly detection, which balances normal and abnormal images."""
    if rows.empty:
        return float('nan')
    if rows['subtask'].iloc[0] == 'Anomaly Detection':
        return 100 * _mean(group['hit'].mean() for _, group in rows.groupby('is_normal'))
    return 100 * rows['hit'].mean()


def score(details):
    """One row per source and a final average, laid out like the official ``*_accuracy.csv``."""
    table = pd.DataFrame(
        {source: {task: _accuracy(rows[rows['subtask'] == task]) for task in SUBTASKS}
         for source, rows in details.groupby('source', sort=False)}
    ).T
    table = table.dropna(axis=1, how='all')
    table['Average'] = table.mean(axis=1)
    table.loc['Average'] = table.mean()
    return table


class MMAD(ImageBaseDataset):
    """39,670 multiple-choice questions on MVTec-AD, MVTec-LOCO, VisA and GoodsAD images."""

    TYPE = 'MCQ'
    force_use_dataset_prompt = True
    PASS_K_HIT_COL = 'hit'
    PASS_K_DETAIL_FORMAT = 'tsv'
    REPO_ID = 'jiang-cc/MMAD'
    REVISION = '13e5c0e403fb9c9a09babfab20027bc03736fb97'
    SPLITS = {
        'MMAD': None, 'MMAD_MVTec': 'MVTec-AD', 'MMAD_MVTec_LOCO': 'MVTec-LOCO',
        'MMAD_VisA': 'VisA', 'MMAD_GoodsAD': 'GoodsAD',
    }

    @classmethod
    def supported_datasets(cls):
        return list(cls.SPLITS)

    def _download(self, filename):
        return hf_hub_download(self.REPO_ID, filename, repo_type='dataset', revision=self.REVISION)

    def _prepare_images(self, paths):
        """Extract the images that are not on disk yet from their source archives."""
        missing = defaultdict(list)
        for path in sorted(set(paths)):
            if not os.path.isfile(os.path.join(self.img_root, path)):
                missing[path.split('/')[0]].append(path)
        for archive, members in missing.items():
            with zipfile.ZipFile(self._download(f'{archive}.zip')) as zf:
                for member in members:
                    zf.extract(member, self.img_root)

    def load_data(self, dataset):
        self.img_root = os.path.join(LMUDataRoot(), 'images', 'MMAD')
        annotations = load(self._download('mmad.json'))
        rows = []
        for query, entry in annotations.items():
            for number, qa in enumerate(entry['conversation'], start=1):
                rows.append({
                    'index': len(rows),
                    'image_path': [entry['random_templates'][0], query],
                    'question': qa['Question'],
                    'question_number': number,
                    'options': json.dumps(list(qa['Options'].values())),
                    'answer': qa['Answer'],
                    'category': MERGED_TYPES.get(qa['type'], qa['type']),
                    'source': source_of(query),
                })
        data = pd.DataFrame(rows)
        if self.SPLITS[dataset] is not None:
            data = data[data['source'] == self.SPLITS[dataset]].reset_index(drop=True)
        self._prepare_images(path for pair in data['image_path'] for path in pair)
        return data

    @staticmethod
    def question_text(line):
        options = json.loads(line['options'])
        choices = ''.join(f"{chr(ord('A') + i)}. {option}\n" for i, option in enumerate(options))
        return f"Question {line['question_number']}: {line['question']} \n{choices}"

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        template, query = self.dump_image(line)
        texts = [INSTRUCTION, ANSWER_HINT, TEMPLATE_HINT]
        msgs = [dict(type='text', value=text) for text in texts]
        msgs += [
            dict(type='image', value=template),
            dict(type='text', value=QUERY_HINT),
            dict(type='image', value=query),
            dict(type='text', value=QUESTION_HINT),
            dict(type='text', value=self.question_text(line)),
        ]
        return msgs

    def evaluate(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        meta = self.data.set_index(self.data['index'].astype(str))
        records = []
        for _, row in data.iterrows():
            item = meta.loc[str(row['index'])]
            response = '' if pd.isna(row['prediction']) else str(row['prediction'])
            query = item['image_path'][1]
            records.append({
                'parsed': parse_answer(response, json.loads(item['options'])),
                'answer': item['answer'],
                'source': item['source'],
                'subtask': item['category'],
                # The official scorer reads the image label from the path, not from the answer.
                'is_normal': 'good' in query,
            })
        records = pd.DataFrame(records)
        data = data.drop(columns=records.columns, errors='ignore').reset_index(drop=True)
        details = pd.concat([data, records], axis=1)
        details['hit'] = details['parsed'] == details['answer']
        dump(details, get_intermediate_file_path(eval_file, '_results', self.PASS_K_DETAIL_FORMAT))
        table = score(details).reset_index(names='source')
        dump(table, get_intermediate_file_path(eval_file, '_acc', 'csv'))
        return table

    @classmethod
    def report_primary_metric(cls, metrics):
        if isinstance(metrics, pd.DataFrame):
            metrics = flatten_summary_metrics(metrics)
        key = 'source=Average|Average'
        if isinstance(metrics, dict) and is_number(metrics.get(key)):
            return {key: float(metrics[key])}
        return super().report_primary_metric(metrics)
