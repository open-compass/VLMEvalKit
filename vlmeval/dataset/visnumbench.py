"""VisNumBench (ICCV 2025), https://huggingface.co/datasets/GML-FMGroup/VisNumBench.

Visual number sense benchmark with 1,913 multiple-choice questions spanning synthetic and
real-world scenes across seven numerical attributes (Angle, Length, Scale, Quantity, Depth,
Area, Volume) and four estimation task types. Prompts and deterministic scoring follow the
official release (https://github.com/GML-FMGroup/mllm_number_sense, MIT). No LLM judge needed.
"""

import io
import json
import os
import re
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load
from vlmeval.smp.status_report import flatten_summary_metrics, is_number
from .image_base import ImageBaseDataset

SCENARIOS = ('synthetic', 'real')
ATTRIBUTES = ('Angle', 'Length', 'Scale', 'Quantity', 'Depth', 'Area', 'Volume')
TASK_CLASSES = (
    'value estimation',
    'value comparison',
    'range estimation',
    'multiplicative estimation',
)

OPTION_SPLIT_RE = re.compile(r'\(([a-eA-E])\)\s*')
ANSWER_PREFIX_RE = re.compile(r'^\s*\(?([a-eA-E])\)?')
EXPLICIT_PATTERNS = [
    re.compile(
        r'(?:final\s+answer|the\s+correct\s+(?:answer|option)|answer|option|choice)\s*'
        r'(?:is|:|=)\s*\(?([a-eA-E])\)?(?![a-zA-Z])',
        re.IGNORECASE,
    ),
    re.compile(r'\\boxed\{\s*\(?([a-eA-E])\)?\s*\}', re.IGNORECASE),
    re.compile(r'\*\*?\(?([a-eA-E])\)?\*\*?(?![a-zA-Z])', re.IGNORECASE),
]
PAREN_CHOICE_RE = re.compile(r'\(([a-eA-E])\)')
STANDALONE_LETTER_RE = re.compile(r'(?<![a-zA-Z0-9])([a-eA-E])(?![a-zA-Z0-9])')


def parse_options(option_str):
    """Parse ``(a) ... (b) ...`` option string into an ordered ``{letter: text}`` dict."""
    if not option_str or pd.isna(option_str):
        return {}
    text = str(option_str).strip()
    matches = list(OPTION_SPLIT_RE.finditer(text))
    options = {}
    for i, match in enumerate(matches):
        letter = match.group(1).upper()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        options[letter] = text[start:end].strip()
    return options


def extract_answer_letter(answer):
    """Extract canonical uppercase letter ``A``-``E`` from an answer like ``(b) 135 degrees``."""
    if answer is None or pd.isna(answer):
        return ''
    match = ANSWER_PREFIX_RE.match(str(answer).strip())
    return match.group(1).upper() if match else ''


def parse_prediction(response, options=None):
    """Deterministically extract the predicted choice letter (``A``-``E``) from model output."""
    if response is None or pd.isna(response):
        return ''
    text = str(response).strip()
    if not text:
        return ''

    valid = set(options.keys()) if options else {'A', 'B', 'C', 'D', 'E'}

    # Strip reasoning blocks if present so extraction focuses on the final response.
    if '</think>' in text:
        tail = text.split('</think>')[-1].strip()
        if tail:
            text = tail

    # Direct single-letter or leading option like "(b)", "B", "B.", "(b) 135 degrees".
    if len(text) == 1 and text.upper() in valid:
        return text.upper()
    leading = re.match(r'^\s*\(([a-eA-E])\)', text)
    if leading and leading.group(1).upper() in valid:
        return leading.group(1).upper()
    leading_dot = re.match(r'^\s*([a-eA-E])\s*[\.\):]\s*', text)
    if leading_dot and leading_dot.group(1).upper() in valid:
        return leading_dot.group(1).upper()

    # Explicit answer phrases (e.g. "The answer is (b)", "\boxed{C}").
    for pattern in EXPLICIT_PATTERNS:
        matches = [m.group(1).upper() for m in pattern.finditer(text)]
        matches = [m for m in matches if m in valid]
        if matches:
            return matches[-1]

    # Parenthesized choice labels matching the official "(a)"-"(e)" notation.
    paren_matches = [m.group(1).upper() for m in PAREN_CHOICE_RE.finditer(text)]
    paren_matches = [m for m in paren_matches if m in valid]
    if paren_matches:
        return paren_matches[-1]

    # Last standalone option letter.
    letters = [m.group(1).upper() for m in STANDALONE_LETTER_RE.finditer(text)]
    letters = [m for m in letters if m in valid]
    if letters:
        return letters[-1]

    # Exact option value fallback when a unique option text appears in the reply.
    if options:
        lowered = text.lower()
        matched = [letter for letter, opt_text in options.items() if opt_text and opt_text.lower() in lowered]
        if len(matched) == 1:
            return matched[0]

    return ''


def _save_image_bytes(image_obj, path):
    """Write a Hugging Face parquet image entry to ``path`` if not already present."""
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.stem}.{os.getpid()}.tmp{path.suffix}')
    if isinstance(image_obj, dict) and image_obj.get('bytes') is not None:
        raw = image_obj['bytes']
        with Image.open(io.BytesIO(raw)) as img:
            img.convert('RGB').save(tmp, format='PNG')
    elif isinstance(image_obj, Image.Image):
        image_obj.convert('RGB').save(tmp, format='PNG')
    elif isinstance(image_obj, (bytes, bytearray)):
        with Image.open(io.BytesIO(image_obj)) as img:
            img.convert('RGB').save(tmp, format='PNG')
    else:
        raise TypeError(f'Unsupported image entry type: {type(image_obj)}')
    tmp.replace(path)


class VisNumBench(ImageBaseDataset):
    """1,913 visual number sense multiple-choice questions (synthetic and real-world)."""

    TYPE = 'MCQ'
    MODALITY = 'IMAGE'
    force_use_dataset_prompt = True
    PASS_K_HIT_COL = 'hit'
    PASS_K_DETAIL_FORMAT = 'tsv'
    REPO_ID = 'GML-FMGroup/VisNumBench'
    REVISION = '06fe707205ab3d297a26e093855ad89621504c9c'
    PARQUET_FILE = 'data/train-00000-of-00001.parquet'
    SPLITS = {
        'VisNumBench': None,
        'VisNumBench_Synthetic': 'synthetic',
        'VisNumBench_Real': 'real',
    }

    @classmethod
    def supported_datasets(cls):
        return list(cls.SPLITS)

    def _download_parquet(self):
        return hf_hub_download(
            repo_id=self.REPO_ID,
            filename=self.PARQUET_FILE,
            repo_type='dataset',
            revision=self.REVISION,
        )

    def load_data(self, dataset):
        if dataset not in self.SPLITS:
            raise ValueError(f'Unknown VisNumBench dataset: {dataset}')
        scenario_filter = self.SPLITS[dataset]
        self.img_root = str(Path(LMUDataRoot()) / 'images' / 'VisNumBench')
        raw_df = pd.read_parquet(self._download_parquet())

        if scenario_filter is not None:
            raw_df = raw_df[raw_df['class'].astype(str).str.lower() == scenario_filter].reset_index(drop=True)

        rows = []
        for idx, row in raw_df.iterrows():
            scenario = str(row['class']).strip().lower()
            sample_id = str(row['id']).strip()
            safe_id = re.sub(r'[^A-Za-z0-9_.-]+', '_', sample_id)
            img_name = f'{scenario}_{safe_id}.png'
            _save_image_bytes(row['image'], Path(self.img_root) / img_name)
            options_map = parse_options(row['option'])
            rows.append({
                'index': idx,
                'sample_id': sample_id,
                'scenario': scenario,
                'question': str(row['question']).strip(),
                'option': str(row['option']).strip(),
                'options_json': json.dumps(options_map),
                'answer_raw': str(row['answer']).strip(),
                'answer': extract_answer_letter(row['answer']),
                'task_class': str(row['task_class']).strip().lower(),
                'category': str(row['Attributes']).strip(),
                'image_path': img_name,
            })
        return pd.DataFrame(rows)

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        prompt = (f"Question: {line['question']}\n"
                  f"Options: {line['option']}\n"
                  'Answer the question based on the most likely options. '
                  'Provide the option letter (e.g., (a), (b), (c), (d), or (e)) for your final answer.')
        return [
            dict(type='image', value=self.dump_image(line)[0]),
            dict(type='text', value=prompt),
        ]

    @staticmethod
    def _summarize(name, frame):
        n = len(frame)
        parsed = int((frame['parsed'] != '').sum())
        acc = 100.0 * float(frame['hit'].mean()) if n else float('nan')
        return {'Category': name, 'N': n, 'Parsed': parsed, 'Accuracy': round(acc, 4)}

    def evaluate(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        if 'prediction' not in data:
            raise ValueError('VisNumBench predictions must include a prediction column')
        meta = self.data.set_index(self.data['index'].astype(str))

        parsed_list = []
        answers = []
        scenarios = []
        attributes = []
        task_classes = []
        for _, row in data.iterrows():
            item = meta.loc[str(row['index'])]
            options_map = json.loads(item['options_json'])
            parsed_list.append(parse_prediction(row['prediction'], options_map))
            answers.append(str(item['answer']).strip().upper())
            scenarios.append(str(item['scenario']))
            attributes.append(str(item['category']))
            task_classes.append(str(item['task_class']))

        details = data.copy().reset_index(drop=True)
        details['parsed'] = parsed_list
        details['answer'] = answers
        details['scenario'] = scenarios
        details['attribute'] = attributes
        details['task_class'] = task_classes
        details['hit'] = details['parsed'] == details['answer']

        dump(details, get_intermediate_file_path(eval_file, '_results', self.PASS_K_DETAIL_FORMAT))

        summary_rows = [self._summarize('Overall', details)]
        for scenario in SCENARIOS:
            sub = details[details['scenario'] == scenario]
            if len(sub):
                summary_rows.append(self._summarize(f'scenario:{scenario}', sub))
        for attr in ATTRIBUTES:
            sub = details[details['attribute'] == attr]
            if len(sub):
                summary_rows.append(self._summarize(f'attribute:{attr}', sub))
        for task_cls in TASK_CLASSES:
            sub = details[details['task_class'] == task_cls]
            if len(sub):
                summary_rows.append(self._summarize(f'task:{task_cls}', sub))

        summary = pd.DataFrame(summary_rows)
        dump(summary, get_intermediate_file_path(eval_file, '_acc', 'csv'))
        return summary

    @classmethod
    def report_primary_metric(cls, metrics):
        if isinstance(metrics, pd.DataFrame):
            metrics = flatten_summary_metrics(metrics)
        key = 'Category=Overall|Accuracy'
        if isinstance(metrics, dict) and is_number(metrics.get(key)):
            return {key: float(metrics[key])}
        return super().report_primary_metric(metrics)
