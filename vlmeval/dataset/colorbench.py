"""ColorBench, https://huggingface.co/datasets/umd-zhou-lab/ColorBench (Apache-2.0), from
"ColorBench: Can VLMs See and Understand the Colorful World? A Comprehensive Benchmark for Color
Perception, Reasoning, and Robustness".

5,885 multiple-choice questions: 955 in 10 perception and reasoning tasks, and 4,930 for color
robustness (493 images, each asked as the original and as 9 recolored versions). Prompt and scoring
follow the authors' code (https://github.com/tianyi-lab/ColorBench, Apache-2.0, commit 3079d46):

- prompt: the direct prompt of ``model/gpt4o_infer.py``, i.e. the ``prompt`` field (question and
  lettered choices) plus "Answer with only the letter ...", with the text before the image;
- scoring: ``check_answer`` / ``unify_ans`` from ``utils/infer_utils.py``, the rule that
  ``evaluation/metrics_eval.py`` applies to open-source models (the authors score GPT and Gemini
  replies with ``extract_letter``, the last letter in the reply, instead);
- metrics: accuracy per task, Perception, Reasoning and Overall over the 955 non-robustness
  questions, and Color Robustness, the share of the 493 robustness images whose original and all
  9 recolored versions are answered correctly (``process_PandR`` and ``process_robustness``).

No LLM judge is needed. Images are written from the released parquet files unchanged.
"""

import os
import re
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load
from vlmeval.smp.status_report import flatten_summary_metrics, is_number
from .image_base import ImageBaseDataset

DIRECT_SUFFIX = (
    '\nAnswer with only the letter that corresponds to the correct option. '
    'Do not repeat the entire answer. Do not explain your reasoning.'
)

# list_tasks_PR in evaluation/metrics_eval.py, in its order.
TASKS_PR = [
    'Color Recognition', 'Color Extraction', 'Object Recognition', 'Color Proportion',
    'Color Comparison', 'Color Counting', 'Object Counting', 'Color Illusion', 'Color Mimicry',
    'Color Blindness',
]
ROBUSTNESS = 'Robustness'


def unify_ans(answer):
    """unify_ans in utils/infer_utils.py."""
    formated_answer = answer.replace('(', '').replace(')', '').lower()
    if formated_answer not in ('a', 'b', 'c', 'd', 'e', 'f'):
        match = re.search(r'\((a|b|c|d|e|f)\)', answer.lower())
        if match:
            formated_answer = match.group(0).replace('(', '').replace(')', '').lower()
    if formated_answer not in ('a', 'b', 'c', 'd', 'e', 'f'):
        match = re.search(r'([a-z])\) \d+', answer.lower())
        if match:
            formated_answer = match.group(1)
    return formated_answer


def check_answer(model_ans, gt_ans):
    """check_answer in utils/infer_utils.py, called by parse_res with the stripped reply."""
    gt_ans = gt_ans.replace('(', '').replace(')', '').lower()
    model_ans = unify_ans(model_ans.strip())
    return model_ans == gt_ans, model_ans


def robustness_image_id(filename):
    """Image id of a robustness question; '12.jpg' is original, '12_seg6_hue90.jpg' recolored."""
    name = filename.split('/')[-1].split('.')[0]
    return int(name.split('_')[0]), '_' not in name


class ColorBench(ImageBaseDataset):
    """ColorBench test split: 955 perception/reasoning questions and 4,930 robustness questions."""

    TYPE = 'MCQ'
    MODALITY = 'IMAGE'
    # Keep the authors' prompt instead of a model's own multiple-choice template.
    force_use_dataset_prompt = True
    PASS_K_HIT_COL = 'hit'
    REPO_ID = 'umd-zhou-lab/ColorBench'
    REVISION = '18863f1ae0fbbd90553f3caa5d09bef5993c04b1'
    FILES = ['data/test-00000-of-00002.parquet', 'data/test-00001-of-00002.parquet']
    N_QUESTIONS = 5885
    DATASET_URL = {'ColorBench': ''}
    DATASET_MD5 = {'ColorBench': None}

    @classmethod
    def supported_datasets(cls):
        return ['ColorBench']

    def load_data(self, dataset):
        import pyarrow.parquet as pq

        self.img_root = str(Path(LMUDataRoot()) / 'images' / 'ColorBench')
        # The images (3.5 GB) stay in the parquet files; dump_image reads one row group at a time.
        self.image_locations = {}
        self._row_group_cache = (None, None)
        columns = ['type', 'task', 'filename', 'prompt', 'question', 'choices', 'answer']
        rows = []
        for filename in self.FILES:
            path = hf_hub_download(self.REPO_ID, filename, repo_type='dataset',
                                   revision=self.REVISION)
            parquet = pq.ParquetFile(path)
            for group in range(parquet.num_row_groups):
                records = parquet.read_row_group(group, columns=columns).to_pylist()
                for offset, record in enumerate(records):
                    index = len(rows)
                    ext = os.path.splitext(record['filename'])[1] or '.png'
                    image_path = f'{index}{ext}'
                    self.image_locations[image_path] = (path, group, offset)
                    rows.append({
                        'index': index, 'question': record['prompt'], 'answer': record['answer'],
                        'category': record['task'], 'l2-category': record['type'],
                        'filename': record['filename'], 'choices': str(list(record['choices'])),
                        'image_path': image_path,
                    })
        if len(rows) != self.N_QUESTIONS:
            raise ValueError(
                f'ColorBench: expected {self.N_QUESTIONS} questions, found {len(rows)}')
        return pd.DataFrame(rows)

    def _image_bytes(self, image_path):
        import pyarrow.parquet as pq

        path, group, offset = self.image_locations[image_path]
        key, images = self._row_group_cache
        if key != (path, group):
            images = pq.ParquetFile(path).read_row_group(group, columns=['image']).column('image')
            self._row_group_cache = ((path, group), images)
        return images[offset].as_py()['bytes']

    def dump_image(self, line):
        path = Path(self.img_root) / line['image_path']
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f'{path.stem}.{os.getpid()}.tmp')
            tmp.write_bytes(self._image_bytes(line['image_path']))
            tmp.replace(path)
        return [str(path)]

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        # gpt4o_infer.py sends the text before the image.
        return [dict(type='text', value=line['question'] + DIRECT_SUFFIX),
                dict(type='image', value=self.dump_image(line)[0])]

    def evaluate(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        parsed = [check_answer('' if pd.isna(p) else str(p), str(a))
                  for p, a in zip(data['prediction'], data['answer'])]
        data['hit'] = [hit for hit, _ in parsed]
        data['pred'] = [pred for _, pred in parsed]
        dump(data, get_intermediate_file_path(eval_file, '_results'))

        pr = data[data['l2-category'] != ROBUSTNESS]
        rows = []

        def add(name, group):
            rows.append({'Category': name, 'N': len(group),
                         'Accuracy': 100 * group['hit'].mean() if len(group) else None})

        add('Overall', pr)
        add('Perception', pr[pr['l2-category'] == 'Perception'])
        add('Reasoning', pr[pr['l2-category'] == 'Reasoning'])
        for task in TASKS_PR:
            add(task, pr[pr['category'] == task])

        # Color Robustness: an image counts when its original and all recolored versions are right.
        rob = data[data['l2-category'] == ROBUSTNESS]
        if len(rob):
            groups = {}
            for filename, hit in zip(rob['filename'], rob['hit']):
                image_id, _ = robustness_image_id(filename)
                groups.setdefault(image_id, []).append(bool(hit))
            robust = sum(all(hits) for hits in groups.values())
            rows.append({'Category': 'Color Robustness', 'N': len(groups),
                         'Accuracy': 100 * robust / len(groups)})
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
