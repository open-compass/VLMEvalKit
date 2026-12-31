"""ECDBench, https://huggingface.co/datasets/ChartFoundation/ECDBench.

1,224 scientific chart images with one descriptive and one reasoning question each (2,448 QA pairs).
The prompt is the bare question after the image, and answers are scored by an LLM judge with the
prompt, decoding settings and verdict parsing of the authors' evaluation code
(https://github.com/yuweiyang-anu/ECD, MIT): ``evaluation/ECDBench/inference_on_ecdbench_*.py`` and
``evaluation/ECDBench/evaluate_on_ecdbench.py``.
"""

import json
import os
import re
import shutil
import tarfile
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from huggingface_hub import hf_hub_download

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load
from vlmeval.smp.status_report import is_number
from vlmeval.utils import track_progress_rich
from .image_base import ImageBaseDataset
from .utils import build_judge
from .utils.judge_util import warn_if_judge_model_changed

JUDGE_SYSTEM_PROMPT = 'You are a helpful assistant.'

# Copied verbatim from evaluate_on_ecdbench.py.
ANSWER_JUDGE_PROMPT = (
    "Your task is to rigorously evaluate whether the VLM's prediction aligns with the expected answer for a question regarding a chart (note: the chart image itself is not provided here). The evaluation should focus solely on factual alignment between the prediction and the ground truth. Minor differences in wording or phrasing are acceptable as long as the core meaning remains consistent. \n"  # noqa: E501
    '\n'
    'For numerical answers, **a margin of error up to 5% is acceptable** unless explicitly stated otherwise in the question. However, partial correctness or incomplete responses should not be considered correct.\n'  # noqa: E501
    '\n'
    '- Question: {question}\n'
    '- Expected Answer: {answer}\n'
    '- Prediction: {prediction}\n'
    '\n'
    'Please respond using the following format:\n'
    'Correctness: (Yes or No)\n'
)

SPLITS = ['descriptive', 'reasoning']


def parse_correctness(response):
    """The authors' ``post_process_model_response``: 1 (yes), 0 (no) or -1 (unparsable)."""
    if not isinstance(response, str):
        return -1
    match = re.search(r'Correctness:\s*(.*)', response, re.IGNORECASE | re.DOTALL)
    if not match:
        return -1
    verdict = match.group(1).strip().lower()
    if 'yes' in verdict:
        return 1
    if 'no' in verdict:
        return 0
    return -1


def judge_one(judge, question, answer, prediction):
    prompt = ANSWER_JUDGE_PROMPT.format(question=question, answer=answer, prediction=prediction)
    output = judge.generate(prompt)
    return dict(judge_output=output, correctness=parse_correctness(output))


class ECDBench(ImageBaseDataset):
    TYPE = 'VQA'
    MODALITY = 'IMAGE'
    DATASET_URL = {'ECDBench': ''}
    DATASET_MD5 = {'ECDBench': None}

    REPO_ID = 'ChartFoundation/ECDBench'
    REVISION = '42cb35d1233cc43bddd8deb320c960fd6d033d73'
    N_QUESTIONS = 2448
    # The authors' evaluation script queries the ``gpt-4o`` alias, which pointed to
    # gpt-4o-2024-08-06 at the time.
    DEFAULT_JUDGE_MODEL = 'gpt-4o-0806'
    LEGACY_JUDGE_MODELS = ('gpt-4o-0806', 'gpt-4o-2024-08-06')
    PASS_K_HIT_COL = 'hit'

    @classmethod
    def supported_datasets(cls):
        return ['ECDBench']

    def _download(self, filename):
        return hf_hub_download(
            self.REPO_ID, filename, repo_type='dataset', revision=self.REVISION,
            local_dir=os.path.join(LMUDataRoot(), 'ECDBench_raw'))

    def _prepare_images(self, image_root):
        if image_root.is_dir() and len(list(image_root.glob('*.png'))) == self.N_QUESTIONS // 2:
            return
        tar_path = self._download('rendered_images.tar')
        image_root.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=image_root.parent) as work_dir:
            with tarfile.open(tar_path) as tar:
                tar.extractall(work_dir, filter='data')
            extracted = Path(work_dir) / 'rendered_images'
            if image_root.exists():
                shutil.rmtree(image_root)
            extracted.replace(image_root)

    def load_data(self, dataset):
        with open(self._download('ECD_Bench_All.json'), encoding='utf-8') as f:
            records = json.load(f)
        if len(records) != self.N_QUESTIONS:
            raise ValueError(f'Expected {self.N_QUESTIONS} ECDBench questions, found {len(records)}.')

        image_root = Path(LMUDataRoot()) / 'images' / 'ECDBench'
        self._prepare_images(image_root)
        rows = []
        for index, record in enumerate(records):
            rows.append(dict(
                index=index,
                question=record['question'],
                answer=record['answer'],
                category=record['split'],
                image_path=str(image_root / record['image_id']),
            ))
        return pd.DataFrame(rows)

    def dump_image(self, line):
        return [line['image_path']]

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        # The authors' inference sends the image, then the question with nothing added.
        return [
            dict(type='image', value=self.dump_image(line)[0]),
            dict(type='text', value=line['question']),
        ]

    def evaluate(self, eval_file, **judge_kwargs):
        judge_name = judge_kwargs.pop('model', self.DEFAULT_JUDGE_MODEL)
        warn_if_judge_model_changed(judge_name, self.LEGACY_JUDGE_MODELS, 'ECDBench')
        nproc = judge_kwargs.pop('nproc', 4)
        # Decoding settings of evaluate_on_ecdbench.py.
        judge_kwargs.setdefault('temperature', 0)
        judge_kwargs.setdefault('top_p', 0.95)
        judge_kwargs.setdefault('max_tokens', 4096)
        judge_kwargs.setdefault('system_prompt', JUDGE_SYSTEM_PROMPT)
        judge = build_judge(model=judge_name, **judge_kwargs)
        if not judge.working():
            warnings.warn('The ECDBench judge API is not working; every answer will be scored as wrong.')

        data = load(eval_file)
        data['prediction'] = [str(x) if not pd.isna(x) else '' for x in data['prediction']]
        safe_name = judge_name.replace('/', '_')
        tmp_file = get_intermediate_file_path(eval_file, f'_{safe_name}', 'pkl')
        cache = load(tmp_file) if os.path.exists(tmp_file) else {}

        todo = [i for i in range(len(data)) if data.iloc[i]['index'] not in cache]
        if todo:
            tasks = [
                (judge, data.iloc[i]['question'], data.iloc[i]['answer'], data.iloc[i]['prediction'])
                for i in todo
            ]
            track_progress_rich(
                judge_one, tasks, nproc=nproc, chunksize=nproc,
                keys=[data.iloc[i]['index'] for i in todo], save=tmp_file)
            cache = load(tmp_file)

        data['judge_output'] = [cache[idx]['judge_output'] for idx in data['index']]
        data['correctness'] = [cache[idx]['correctness'] for idx in data['index']]
        # Unparsable verdicts (-1) count as wrong, as in the authors' script.
        data['hit'] = (data['correctness'] == 1).astype(int)
        dump(data, get_intermediate_file_path(eval_file, '_results'))

        rows = [dict(Category='Overall', N=len(data), Accuracy=100 * data['hit'].mean())]
        for split in SPLITS:
            sub = data[data['category'] == split]
            if len(sub):
                rows.append(dict(Category=split, N=len(sub), Accuracy=100 * sub['hit'].mean()))
        score = pd.DataFrame(rows)
        dump(score, get_intermediate_file_path(eval_file, '_acc', 'csv'))
        return score

    @classmethod
    def report_primary_metric(cls, metrics):
        key = 'Category=Overall|Accuracy'
        if isinstance(metrics, dict) and is_number(metrics.get(key)):
            return {key: float(metrics[key])}
        return super().report_primary_metric(metrics)
