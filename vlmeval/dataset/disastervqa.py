"""DisasterVQA benchmark, https://arxiv.org/abs/2601.13839.

Official resources:
- Dataset: https://huggingface.co/datasets/QCRI/DisasterVQA
- Code: https://github.com/qcri/DisasterVQA

DisasterVQA contains 4,405 expert-verified question-answer pairs over 1,395
disaster images. It mixes Yes/No, multiple-choice, and open-ended questions.
Following the official evaluation, every prediction is first normalized by an
LLM judge. Yes/No and open-ended questions use accuracy, while multiple-choice
questions use micro precision, recall, and F1 over the selected option sets.
"""

import hashlib
import json
import os.path as osp
import re
import shutil
from collections import defaultdict
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load, md5
from vlmeval.smp.status_report import flatten_summary_metrics, is_number
from ..utils import track_progress_rich
from .image_base import ImageBaseDataset
from .utils import build_judge

BINARY_JUDGE_PROMPT = '''We asked another LLM to answer some binary (Yes/No) questions, where the model was instructed to provide its answers in a json format as the following: {{"Model_answer": <model_output>}}
Your job as a judge is to extract and parse a binary answer from the given output and decide whether it is “Yes” or “No.”

Input:
  Question: {question}
  Model Output: {model_output}

Instructions:
- Read the question and the model’s output.
- Extract the model answer from the raw text either yes or no.
- Output exactly one word: either “Yes” or “No”, with no additional commentary.
'''  # noqa: E501

MCQ_JUDGE_PROMPT = '''We asked another LLM to answer a set of multiple‑choice questions, where the model was instructed to provide its answers in a json format as the following: {{"Model_answer": <model_output>}}
Your job as a judge is to read its raw output and parse which choice(s) it selected. Specifically, your only task is to extract the letter(s) corresponding to the model’s answer and return them as a JSON-style list.

Input:
  Question: {question}
  Choices:
    {choices_formatted}
  Model Output: {model_output}

Instructions:
- Read the question, the lettered choices, and the model’s output.
- Identify which choice(s) (A, B, C, D) the model’s output corresponds to.
- If more than one option applies, include all matching letters.
- Output only a JSON-style list of uppercase letters, for example:
    ["A"]
    ["A","C"]
    ["B","D","E"]
- Do not include any extra text or formatting only the JSON array.
'''  # noqa: E501

OPEN_JUDGE_PROMPT = '''We asked another LLM to answer open‑ended questions, where the model was instructed to provide its answers in a json format as the following: {{"Model_answer": <model_output>}}
Your job as a judge is to check whether the model’s exact answer phrase has the same meaning as any of the ground‑truth answers.

Input:
  Question: {question}
  Model Output: {model_output}
  Ground‑Truth Answers: {ground_truth}

Instructions:
  - Read the question, model output, and the groundtruth answers.
  - Extract the exact answer phrase from the model’s raw output.
  - Map the extracted phrase to its core meaning, matching:
      • Synonyms
      • Number words vs. digits
      • Multi‑word equivalents
      • Combinations of ground‑truth terms (e.g., “building structure” matches both “building” and “structure”)
  - Compare the mapped meaning against the ground‑truth answers.
  - Decide “Right” if there is a match, otherwise “Wrong”.
  - Output exactly one JSON object with:
    {{"decision": "<Right|Wrong>", "answer": "<the exact answer phrase>"}}
  - Do not include any additional text or explanation.
'''  # noqa: E501

QUESTION_TYPES = ('Yes/No', 'Multiple-Choice', 'Open-Ended')
CRISIS_CATEGORIES = {
    'SA-1': 'Hazard Type & Severity',
    'SA-2': 'Built Environment Damage',
    'SA-3': 'Utilities Status & Damage',
    'SA-4': 'Access & Inaccessibility',
    'SA-5': 'Movement Restrictions & Controls',
    'SA-6': 'Population & Asset Exposure',
    'SA-7': 'Water & Flood Characteristics',
    'SA-8': 'Environmental/Terrain Context',
    'AT-1': 'Search and Rescue',
    'AT-2': 'Debris Clearance & Earthmoving',
    'AT-3': 'Firefighting',
    'OT-1': 'Other Useful Information',
}


def _strip_code_fence(text):
    text = str(text or '').strip()
    text = re.sub(r'^```(?:json)?\s*', '', text, flags=re.I)
    text = re.sub(r'\s*```$', '', text)
    return text.strip()


def _parse_json_value(text, opener, closer):
    text = _strip_code_fence(text)
    patterns = [re.escape(opener) + r'[\s\S]*' + re.escape(closer)]
    if opener != closer:
        patterns.append(re.escape(opener) + r'[\s\S]*?' + re.escape(closer))
    for pattern in patterns:
        for match in re.finditer(pattern, text):
            try:
                return json.loads(match.group(0))
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
    return None


def parse_judge_response(question_type, response, choices=None):
    """Normalize a judge response into the official DisasterVQA answer type."""
    response = _strip_code_fence(response)
    if question_type == 'Yes/No':
        matches = re.findall(r'\b(yes|no)\b', response, flags=re.I)
        if not matches:
            return None
        return matches[0].capitalize()

    if question_type == 'Multiple-Choice':
        parsed = _parse_json_value(response, '[', ']')
        if not isinstance(parsed, list):
            return None
        labels = [str(label).strip().upper() for label in parsed]
        valid_labels = set(choices or {})
        if any(label not in valid_labels for label in labels):
            return None
        return sorted(set(labels))

    if question_type == 'Open-Ended':
        parsed = _parse_json_value(response, '{', '}')
        if not isinstance(parsed, dict):
            return None
        decision = str(parsed.get('decision', '')).strip().lower()
        if decision not in ('right', 'wrong'):
            return None
        return {
            'decision': decision.capitalize(),
            'answer': str(parsed.get('answer', '')),
        }

    return None


def format_choices(choices):
    return '\n'.join(f'    {label}: {text}' for label, text in choices.items())


def build_inference_prompt(question, question_type, choices=None):
    """Build the official zero-shot prompt, including the MCQ option list."""
    hints = {
        'Yes/No': 'your response should be either "Yes" or "No".',
        'Multiple-Choice': 'your response should be all that apply from "A", "B", "C", or "D".',
        'Open-Ended': 'your response should be one or two words only.',
    }
    format_hint = hints.get(question_type, 'your response should be clear.')
    if question_type == 'Multiple-Choice' and choices:
        question = f'{question}\n\nChoices:\n{format_choices(choices)}'
    return (
        question + '\n\n'
        'You must provide your response in the following structured JSON format:\n'
        '{\n'
        f'  "Model_answer": "<{format_hint}>"\n'
        '}'
    )


def _judge_prompt(question_type, question, prediction, groundtruth, choices):
    if question_type == 'Yes/No':
        return BINARY_JUDGE_PROMPT.format(
            question=question,
            model_output=_strip_code_fence(prediction),
        )
    if question_type == 'Multiple-Choice':
        return MCQ_JUDGE_PROMPT.format(
            question=question,
            choices_formatted=format_choices(choices),
            model_output=_strip_code_fence(prediction),
        )
    if question_type == 'Open-Ended':
        return OPEN_JUDGE_PROMPT.format(
            question=question,
            model_output=_strip_code_fence(prediction),
            ground_truth=json.dumps(groundtruth),
        )
    raise ValueError(f'Unknown DisasterVQA question type: {question_type!r}')


def _judge_one(judge, prompt, question_type, choices):
    try:
        response = judge.generate([dict(type='text', value=prompt)])
        if isinstance(response, dict):
            response = response.get('prediction', '')
        raw_response = str(response)
        parsed = parse_judge_response(question_type, raw_response, choices)
        return {
            'raw_response': raw_response,
            'parsed': parsed,
            'ok': parsed is not None,
            'error': None if parsed is not None else 'judge response could not be parsed',
        }
    except Exception as exc:  # A single failed judge call must not discard other samples.
        return {
            'raw_response': '',
            'parsed': None,
            'ok': False,
            'error': f'{type(exc).__name__}: {exc}',
        }


def _set_scores(prediction, groundtruth):
    predicted = set(prediction or [])
    expected = set(groundtruth or [])
    return len(predicted & expected), len(predicted - expected), len(expected - predicted)


def _metric_row(records, split, group):
    yesno = [record for record in records if record['question_type'] == 'Yes/No']
    mcq = [record for record in records if record['question_type'] == 'Multiple-Choice']
    opened = [record for record in records if record['question_type'] == 'Open-Ended']

    yesno_correct = sum(record['hit'] for record in yesno)
    open_correct = sum(record['hit'] for record in opened)
    tp = fp = fn = 0
    for record in mcq:
        item_tp, item_fp, item_fn = _set_scores(record['parsed'], record['groundtruth'])
        tp += item_tp
        fp += item_fp
        fn += item_fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    task_metrics = []
    if yesno:
        task_metrics.append(yesno_correct / len(yesno))
    if opened:
        task_metrics.append(open_correct / len(opened))
    if mcq:
        task_metrics.append(f1)

    return {
        'split': split,
        'group': group,
        'n': len(records),
        'yesno_n': len(yesno),
        'yesno_accuracy': yesno_correct / len(yesno) if yesno else float('nan'),
        'open_n': len(opened),
        'open_accuracy': open_correct / len(opened) if opened else float('nan'),
        'mcq_n': len(mcq),
        'mcq_precision': precision if mcq else float('nan'),
        'mcq_recall': recall if mcq else float('nan'),
        'mcq_f1': f1 if mcq else float('nan'),
        'exact_match': (sum(record['hit'] for record in records) / len(records)
                        if records else float('nan')),
        'mean_task_score': sum(task_metrics) / len(task_metrics) if task_metrics else float('nan'),
        'judge_failed': sum(not record['judge_ok'] for record in records),
    }


def _metrics(records):
    rows = [_metric_row(records, 'Overall', 'Overall')]

    def add_breakdown(name, key):
        groups = defaultdict(list)
        for record in records:
            value = record.get(key)
            if pd.isna(value) or str(value).strip() == '':
                value = 'N/A'
            groups[str(value)].append(record)
        for value, group_records in sorted(groups.items()):
            rows.append(_metric_row(group_records, name, value))

    add_breakdown('QuestionType', 'question_type')
    add_breakdown('DisasterType', 'disaster_type')
    add_breakdown('Region', 'region')
    add_breakdown('CrisisInfoType', 'crisis_info_type')
    add_breakdown('CrisisInfoCode', 'crisis_info_code')
    add_breakdown('HumanitarianCategory', 'crisis_category')
    return pd.DataFrame(rows)


class DisasterVQA(ImageBaseDataset):
    TYPE = 'VQA'
    DEFAULT_JUDGE_MODEL = 'gpt-4o'
    force_use_dataset_prompt = True
    PASS_K_HIT_COL = 'hit'
    PASS_K_DETAIL_FORMAT = 'tsv'

    HF_REPO_ID = 'QCRI/DisasterVQA'
    HF_REVISION = 'f341ce34814a93bad8abfe73da898a309116a59e'
    ANNOTATION_FILE = 'disastervqa_annotations.jsonl'
    ANNOTATION_MD5 = 'b879989c77a0dd3181f913d1da82b5d0'
    EXPECTED_ITEMS = 4405
    EXPECTED_IMAGES = 1395
    EXPECTED_COUNTS = {'Yes/No': 2153, 'Multiple-Choice': 1693, 'Open-Ended': 559}

    @classmethod
    def supported_datasets(cls):
        return ['DisasterVQA']

    @classmethod
    def _prepare_annotation(cls, target):
        target = Path(target)
        if target.is_file() and md5(str(target)) == cls.ANNOTATION_MD5:
            return
        cached = hf_hub_download(
            repo_id=cls.HF_REPO_ID,
            repo_type='dataset',
            revision=cls.HF_REVISION,
            filename=cls.ANNOTATION_FILE,
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cached, target)
        if md5(str(target)) != cls.ANNOTATION_MD5:
            raise ValueError(f'DisasterVQA annotation checksum mismatch: {target}')

    @classmethod
    def _prepare_images(cls, img_root, image_paths):
        img_root = Path(img_root)
        missing = [path for path in image_paths if not (img_root / path).is_file()]
        if not missing:
            return
        snapshot_download(
            repo_id=cls.HF_REPO_ID,
            repo_type='dataset',
            revision=cls.HF_REVISION,
            local_dir=str(img_root.parent),
            allow_patterns=['DisasterVQA/*/*.jpg', 'DisasterVQA/*/*.jpeg', 'DisasterVQA/*/*.png'],
            max_workers=16,
        )
        missing = [path for path in image_paths if not (img_root / path).is_file()]
        if missing:
            raise FileNotFoundError(
                f'DisasterVQA is missing {len(missing)} images below {img_root}; '
                f'first missing path: {missing[0]}'
            )

    def load_data(self, dataset):
        root = Path(LMUDataRoot()) / dataset
        annotation = root / self.ANNOTATION_FILE
        self.img_root = str(Path(LMUDataRoot()) / 'images' / dataset)
        self._prepare_annotation(annotation)

        entries = []
        with open(annotation, encoding='utf-8') as file:
            for line in file:
                if line.strip():
                    entries.append(json.loads(line))
        if len(entries) != self.EXPECTED_ITEMS:
            raise ValueError(
                f'DisasterVQA: expected {self.EXPECTED_ITEMS} entries, found {len(entries)}'
            )

        rows = []
        image_paths = set()
        for entry in entries:
            question_type = entry['question_type']
            if question_type == 'Binary':
                question_type = 'Yes/No'
            if question_type not in QUESTION_TYPES:
                raise ValueError(f'Unknown DisasterVQA question type: {question_type!r}')
            raw_image_path = str(entry['image_path'])
            prefix = f'{dataset}/'
            image_path = (raw_image_path[len(prefix):]
                          if raw_image_path.startswith(prefix) else raw_image_path)
            image_paths.add(image_path)
            choices = entry.get('choices') or {}
            rows.append({
                'index': str(entry['question_id']),
                'image_id': str(entry['image_id']),
                'image_path': image_path,
                'question': entry['question'],
                'question_type': question_type,
                'answer': json.dumps(entry['groundtruth_answer'], ensure_ascii=False),
                'choices': json.dumps(choices, ensure_ascii=False),
                'disaster_type': entry.get('disaster_type', ''),
                'dataset_source': entry.get('dataset_source', ''),
                'region': entry.get('region'),
                'crisis_info_type': entry.get('crisis_info_type', ''),
                'crisis_info_code': entry.get('crisis_info_code', ''),
                'crisis_category': CRISIS_CATEGORIES.get(
                    entry.get('crisis_info_code'), 'Other Useful Information'
                ),
            })

        data = pd.DataFrame(rows)
        if data['index'].duplicated().any():
            raise ValueError('DisasterVQA annotations contain duplicate question IDs')
        if len(image_paths) != self.EXPECTED_IMAGES:
            raise ValueError(
                f'DisasterVQA: expected {self.EXPECTED_IMAGES} images, found {len(image_paths)}'
            )
        counts = data['question_type'].value_counts().to_dict()
        if counts != self.EXPECTED_COUNTS:
            raise ValueError(f'DisasterVQA question-type counts differ from the paper: {counts}')

        self._prepare_images(self.img_root, sorted(image_paths))
        return data

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        choices = json.loads(line['choices']) if line.get('choices') else {}
        prompt = build_inference_prompt(line['question'], line['question_type'], choices)
        image = self.dump_image(line)[0]
        # The official implementation sends the text before the image.
        return [
            dict(type='text', value=prompt),
            dict(type='image', value=image),
        ]

    def evaluate(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        if isinstance(data, list):
            data = pd.DataFrame(data)
        if 'prediction' not in data:
            raise ValueError('DisasterVQA predictions must include a prediction column')
        data['index'] = data['index'].astype(str)
        if data['index'].duplicated().any():
            raise ValueError('DisasterVQA requires exactly one prediction per question')
        if set(data['index']) != set(self.data['index']):
            raise ValueError(
                'DisasterVQA predictions do not cover exactly the benchmark question IDs'
            )

        meta = self.data.set_index('index')
        judge_kwargs = dict(judge_kwargs)
        judge_name = str(judge_kwargs.get('model') or self.DEFAULT_JUDGE_MODEL)
        judge_kwargs.setdefault('model', judge_name)
        judge_kwargs.setdefault('max_tokens', 200)
        judge_kwargs.setdefault('temperature', 0)
        nproc = judge_kwargs.pop('nproc', 4)
        cache_name = re.sub(r'[^A-Za-z0-9_.-]+', '_', judge_name)
        cache_file = get_intermediate_file_path(eval_file, f'_{cache_name}_judge', 'pkl')
        cache = load(cache_file) if osp.exists(cache_file) else {}

        tasks = []
        cache_keys = []
        for _, row in data.iterrows():
            item = meta.loc[row['index']]
            prediction = '' if pd.isna(row['prediction']) else str(row['prediction'])
            cache_key = f"{row['index']}:{hashlib.sha256(prediction.encode()).hexdigest()[:16]}"
            cache_keys.append(cache_key)
            if cache_key in cache and cache[cache_key].get('ok'):
                continue
            choices = json.loads(item['choices']) if item['choices'] else {}
            prompt = _judge_prompt(
                item['question_type'],
                item['question'],
                prediction,
                json.loads(item['answer']),
                choices,
            )
            tasks.append((prompt, item['question_type'], tuple(choices)))

        if tasks:
            judge = build_judge(**judge_kwargs)
            pending_keys = [
                key for key in cache_keys
                if key not in cache or not cache[key].get('ok')
            ]
            track_progress_rich(
                lambda current_judge, task: _judge_one(current_judge, *task),
                [(judge, task) for task in tasks],
                nproc=nproc,
                keys=pending_keys,
                save=cache_file,
            )
            cache = load(cache_file)

        records = []
        judged_rows = []
        for (_, row), cache_key in zip(data.iterrows(), cache_keys):
            item = meta.loc[row['index']]
            if cache_key not in cache:
                raise RuntimeError(f'Judge result missing for DisasterVQA sample {row["index"]}')
            judged = cache[cache_key]
            parsed = judged.get('parsed')
            groundtruth = json.loads(item['answer'])
            question_type = item['question_type']
            if question_type == 'Yes/No':
                hit = parsed == groundtruth
            elif question_type == 'Open-Ended':
                hit = isinstance(parsed, dict) and parsed.get('decision', '').lower() == 'right'
            else:
                hit = set(parsed or []) == set(groundtruth)
            records.append({
                'index': row['index'],
                'question_type': question_type,
                'disaster_type': item['disaster_type'],
                'region': item['region'],
                'crisis_info_type': item['crisis_info_type'],
                'crisis_info_code': item['crisis_info_code'],
                'crisis_category': item['crisis_category'],
                'groundtruth': groundtruth,
                'parsed': parsed,
                'judge_ok': bool(judged.get('ok')),
                'hit': bool(hit),
            })
            judged_rows.append({
                **row.to_dict(),
                'question_type': question_type,
                'disaster_type': item['disaster_type'],
                'region': item['region'],
                'crisis_info_type': item['crisis_info_type'],
                'crisis_info_code': item['crisis_info_code'],
                'crisis_category': item['crisis_category'],
                'groundtruth': json.dumps(groundtruth, ensure_ascii=False),
                'parsed': json.dumps(parsed, ensure_ascii=False),
                'judge_raw_response': judged.get('raw_response', ''),
                'judge_ok': bool(judged.get('ok')),
                'judge_error': judged.get('error'),
                'hit': bool(hit),
            })

        metrics = _metrics(records)
        dump(pd.DataFrame(judged_rows), get_intermediate_file_path(eval_file, '_results', 'tsv'))
        dump(metrics, get_intermediate_file_path(eval_file, '_acc', 'csv'))
        return metrics

    @classmethod
    def report_primary_metric(cls, metrics):
        if isinstance(metrics, pd.DataFrame):
            metrics = flatten_summary_metrics(metrics)
        if isinstance(metrics, dict):
            prefix = 'split=Overall|group=Overall|'
            result = {}
            for source, name in (
                ('yesno_accuracy', 'Yes/No Accuracy'),
                ('open_accuracy', 'Open-Ended Accuracy'),
                ('mcq_f1', 'MCQ F1'),
            ):
                key = prefix + source
                if is_number(metrics.get(key)):
                    result[name] = float(metrics[key])
            if result:
                return result
        return super().report_primary_metric(metrics)
