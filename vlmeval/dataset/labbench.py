"""LAB-Bench Multimodal (2024), https://huggingface.co/datasets/futurehouse/lab-bench.

Scientific biology multimodal multiple-choice benchmark from FutureHouse (arXiv:2407.10362)
spanning ``FigQA`` (181 scientific figure questions) and ``TableQA`` (244 single- and
multi-image scientific table questions; 425 total). Prompts, abstention choice
(``Insufficient information to answer the question``), and deterministic ``Accuracy`` /
``Precision`` / ``Coverage`` scoring follow the official release
(https://github.com/Future-House/LAB-Bench, CC-BY-SA-4.0). No LLM judge is needed.
"""

import hashlib
import io
import json
import os
import random
import re
import string
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load
from vlmeval.smp.status_report import flatten_summary_metrics, is_number
from .image_base import ImageBaseDataset

ALPHABET = string.ascii_uppercase
REFUSE_CHOICE = 'Insufficient information to answer the question'
SUBSETS = ('FigQA', 'TableQA')

PARQUET_FILES = {
    'FigQA': 'FigQA/train-00000-of-00001.parquet',
    'TableQA': 'TableQA/train-00000-of-00001.parquet',
}

# Official prompt template from Future-House/LAB-Bench (labbench/zero_shot.py).
MCQ_INSTRUCT_TEMPLATE = (
    'The following is a multiple choice question about biology.\n'
    'Please answer by responding with the letter of the correct answer.\n\n'
    'Question: {question}\n\n'
    'Options:\n'
    '{options}\n\n'
    'You MUST include the letter of the correct answer within the following tags: '
    '[ANSWER] and [/ANSWER].\n'
    "For example, '[ANSWER]<answer>[/ANSWER]', where <answer> is the correct letter.\n"
    'Always answer in exactly this format of a single letter between the two tags, '
    'even if you are unsure.\n'
    'We require this because we use automatic parsing.')

ANSWER_TAG_RE = re.compile(r'\[ANSWER\]\s*(.*?)\s*\[/ANSWER\]', re.IGNORECASE | re.DOTALL)
XML_ANSWER_TAG_RE = re.compile(r'<ANSWER>\s*(.*?)\s*</ANSWER>', re.IGNORECASE | re.DOTALL)
EXPLICIT_PATTERNS = (
    re.compile(
        r'(?:final\s+answer|the\s+correct\s+(?:answer|option)|answer|option|choice)\s*'
        r'(?:is|:|=)\s*\(?([A-Za-z])\)?(?![A-Za-z])',
        re.IGNORECASE,
    ),
    re.compile(r'\\boxed\{\s*\(?([A-Za-z])\)?\s*\}', re.IGNORECASE),
    re.compile(r'\*\*\s*\(?([A-Z])\)?\s*\*\*(?![A-Za-z])'),
)
LEADING_OPTION_RE = re.compile(r'^\s*\(?([A-Za-z])\)?(?:\s*[\.\):]|\s*$)')
PAREN_CHOICE_RE = re.compile(r'\(([A-Z])\)')
STANDALONE_UPPER_RE = re.compile(r'(?<![A-Za-z0-9])([A-Z])(?![A-Za-z0-9])')


def _to_list(value):
    """Normalize a parquet list/ndarray/scalar field into a Python list."""
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    if pd.isna(value):
        return []
    return [value]


def build_deterministic_choices(sample_id, ideal, distractors):
    """Construct reproducibly shuffled ``(A) ...`` options with the official abstention choice.

    Returns ``(options_map, answer_letter, unsure_letter)`` where ``options_map`` is an
    ordered ``{letter: option_text}`` dict seeded deterministically from ``sample_id``.
    """
    ideal_str = str(ideal).strip()
    distractor_strs = [str(d).strip() for d in _to_list(distractors)]
    choices = [ideal_str, REFUSE_CHOICE, *distractor_strs]
    n_choices = len(choices)
    if n_choices > len(ALPHABET):
        raise ValueError(f'Too many choices ({n_choices}) for sample {sample_id}')

    seed = int(hashlib.sha256(str(sample_id).encode('utf-8')).hexdigest()[:16], 16)
    perm = list(range(n_choices))
    random.Random(seed).shuffle(perm)

    options_map = {ALPHABET[pos]: choices[orig_idx] for pos, orig_idx in enumerate(perm)}
    answer_letter = ALPHABET[perm.index(0)]
    unsure_letter = ALPHABET[perm.index(1)]
    return options_map, answer_letter, unsure_letter


def _extract_letter_from_span(span, valid):
    """Extract a valid option letter from inside an explicit tag span."""
    text = span.strip()
    if not text:
        return ''
    if len(text) == 1 and text.upper() in valid:
        return text.upper()
    leading = LEADING_OPTION_RE.match(text)
    if leading and leading.group(1).upper() in valid:
        return leading.group(1).upper()
    parens = [m.group(1).upper() for m in PAREN_CHOICE_RE.finditer(text) if m.group(1) in valid]
    if parens:
        return parens[-1]
    uppers = [
        m.group(1).upper() for m in STANDALONE_UPPER_RE.finditer(text) if m.group(1) in valid
    ]
    if uppers:
        return uppers[-1]
    return ''


def parse_prediction(response, options=None):
    """Deterministically extract the predicted choice letter from a LAB-Bench model response."""
    if response is None or (not isinstance(response, str) and pd.isna(response)):
        return ''
    text = str(response).strip()
    if not text:
        return ''

    valid = set(options.keys()) if options else set(ALPHABET[:10])

    # Strip reasoning blocks so extraction targets the final answer.
    if '</think>' in text:
        tail = text.split('</think>')[-1].strip()
        if tail:
            text = tail

    # 1. Official [ANSWER]...[/ANSWER] and <ANSWER>...</ANSWER> tags.
    for tag_re in (ANSWER_TAG_RE, XML_ANSWER_TAG_RE):
        tag_matches = list(tag_re.finditer(text))
        for match in reversed(tag_matches):
            span = match.group(1)
            letter = _extract_letter_from_span(span, valid)
            if letter:
                return letter
            if options:
                lowered_span = span.strip().lower()
                exact = [k for k, v in options.items() if v and v.strip().lower() == lowered_span]
                if len(exact) == 1:
                    return exact[0]

    # 2. Direct single-letter or leading option like "(B)", "B", "B.".
    if len(text) == 1 and text.upper() in valid:
        return text.upper()
    leading = re.match(r'^\s*\(([A-Za-z])\)', text)
    if leading and leading.group(1).upper() in valid:
        return leading.group(1).upper()
    leading_punct = re.match(r'^\s*([A-Za-z])\s*[\.\):](?:\s|$)', text)
    if leading_punct and leading_punct.group(1).upper() in valid:
        return leading_punct.group(1).upper()

    # 3. Explicit answer phrases, \boxed{X}, or bold **X**.
    for pattern in EXPLICIT_PATTERNS:
        matches = [
            m.group(1).upper() for m in pattern.finditer(text) if m.group(1).upper() in valid
        ]
        if matches:
            return matches[-1]

    # 4. Last parenthesized uppercase option label "(C)".
    paren_matches = [m.group(1) for m in PAREN_CHOICE_RE.finditer(text) if m.group(1) in valid]
    if paren_matches:
        return paren_matches[-1]

    # 5. Last standalone uppercase option letter (avoids misreading lowercase article "a").
    letters = [m.group(1) for m in STANDALONE_UPPER_RE.finditer(text) if m.group(1) in valid]
    if letters:
        return letters[-1]

    # 6. Exact option text fallback when a unique option appears in the reply.
    if options:
        lowered = text.lower()
        matched = [
            letter for letter, opt_text in options.items()
            if opt_text and opt_text.lower() in lowered
        ]
        if len(matched) == 1:
            return matched[0]

    return ''


def _to_rgb_white_bg(img):
    """Convert a PIL image to RGB, compositing transparency onto a white background."""
    if img.mode in ('RGBA', 'LA') or (img.mode == 'P' and 'transparency' in img.info):
        rgba = img.convert('RGBA')
        bg = Image.new('RGB', rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        return bg
    return img.convert('RGB')


def _save_image_entry(image_obj, path):
    """Persist a Hugging Face parquet image entry to ``path`` as an RGB PNG."""
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.stem}.{os.getpid()}.tmp{path.suffix}')
    if isinstance(image_obj, dict) and image_obj.get('bytes') is not None:
        with Image.open(io.BytesIO(image_obj['bytes'])) as img:
            _to_rgb_white_bg(img).save(tmp, format='PNG')
    elif isinstance(image_obj, Image.Image):
        _to_rgb_white_bg(image_obj).save(tmp, format='PNG')
    elif isinstance(image_obj, (bytes, bytearray)):
        with Image.open(io.BytesIO(image_obj)) as img:
            _to_rgb_white_bg(img).save(tmp, format='PNG')
    else:
        raise TypeError(f'Unsupported image entry type: {type(image_obj)}')
    tmp.replace(path)


class LABBench(ImageBaseDataset):
    """LAB-Bench multimodal scientific biology MCQ benchmark (FigQA + TableQA)."""

    TYPE = 'MCQ'
    MODALITY = 'IMAGE'
    force_use_dataset_prompt = True
    PASS_K_HIT_COL = 'hit'
    PASS_K_DETAIL_FORMAT = 'tsv'
    REPO_ID = 'futurehouse/lab-bench'
    REVISION = '5c77cec648430f30611808808861eb86f81d5eaa'
    SPLITS = {
        'LABBench': SUBSETS,
        'LABBench_FigQA': ('FigQA', ),
        'LABBench_TableQA': ('TableQA', ),
    }

    @classmethod
    def supported_datasets(cls):
        return list(cls.SPLITS)

    def _download_parquet(self, subset):
        return hf_hub_download(
            repo_id=self.REPO_ID,
            filename=PARQUET_FILES[subset],
            repo_type='dataset',
            revision=self.REVISION,
        )

    def load_data(self, dataset):
        if dataset not in self.SPLITS:
            raise ValueError(f'Unknown LABBench dataset: {dataset}')
        subsets = self.SPLITS[dataset]
        self.img_root = str(Path(LMUDataRoot()) / 'images' / 'LABBench')

        rows = []
        idx = 0
        for subset in subsets:
            raw_df = pd.read_parquet(self._download_parquet(subset))
            for _, row in raw_df.iterrows():
                sample_id = str(row['id']).strip()
                safe_id = re.sub(r'[^A-Za-z0-9_.-]+', '_', sample_id)
                if subset == 'FigQA':
                    img_name = f'FigQA_{safe_id}.png'
                    _save_image_entry(row['figure'], Path(self.img_root) / img_name)
                    image_path = img_name
                    num_images = 1
                else:
                    table_imgs = _to_list(row['tables'])
                    if not table_imgs:
                        raise ValueError(f'Empty tables list for TableQA sample {sample_id}')
                    img_names = []
                    for img_idx, table_img in enumerate(table_imgs):
                        img_name = f'TableQA_{safe_id}_{img_idx}.png'
                        _save_image_entry(table_img, Path(self.img_root) / img_name)
                        img_names.append(img_name)
                    image_path = img_names[0] if len(img_names) == 1 else img_names
                    num_images = len(img_names)

                options_map, answer, unsure_choice = build_deterministic_choices(
                    sample_id, row['ideal'], row['distractors'])
                options_text = '\n'.join(f'({letter}) {opt}'
                                         for letter, opt in options_map.items())
                rows.append({
                    'index': idx,
                    'sample_id': sample_id,
                    'subset': subset,
                    'subtask': str(row.get('subtask', '')).strip(),
                    'question': str(row['question']).strip(),
                    'options_text': options_text,
                    'options_json': json.dumps(options_map, ensure_ascii=False),
                    'ideal': str(row['ideal']).strip(),
                    'answer': answer,
                    'unsure_choice': unsure_choice,
                    'num_images': num_images,
                    'image_path': image_path,
                })
                idx += 1
        return pd.DataFrame(rows)

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        prompt = MCQ_INSTRUCT_TEMPLATE.format(
            question=line['question'],
            options=line['options_text'],
        )
        msgs = [dict(type='image', value=p) for p in self.dump_image(line)]
        msgs.append(dict(type='text', value=prompt))
        return msgs

    @staticmethod
    def _summarize(name, frame):
        n = len(frame)
        parsed = int((frame['parsed'] != '').sum())
        n_correct = int(frame['hit'].sum())
        n_sure = int(frame['sure'].sum())
        acc = 100.0 * n_correct / n if n else float('nan')
        prec = 100.0 * n_correct / n_sure if n_sure else 0.0
        cov = 100.0 * n_sure / n if n else float('nan')
        return {
            'Category': name,
            'N': n,
            'Parsed': parsed,
            'Accuracy': round(acc, 4),
            'Precision': round(prec, 4),
            'Coverage': round(cov, 4),
        }

    def evaluate(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        if 'prediction' not in data:
            raise ValueError('LABBench predictions must include a prediction column')
        meta = self.data.set_index(self.data['index'].astype(str))

        parsed_list = []
        answers = []
        unsure_choices = []
        subsets = []
        num_images = []
        for _, row in data.iterrows():
            item = meta.loc[str(row['index'])]
            options_map = json.loads(item['options_json'])
            parsed_list.append(parse_prediction(row['prediction'], options_map))
            answers.append(str(item['answer']).strip().upper())
            unsure_choices.append(str(item['unsure_choice']).strip().upper())
            subsets.append(str(item['subset']))
            num_images.append(int(item['num_images']))

        details = data.copy().reset_index(drop=True)
        details['parsed'] = parsed_list
        details['answer'] = answers
        details['unsure_choice'] = unsure_choices
        details['subset'] = subsets
        details['num_images'] = num_images
        details['hit'] = details['parsed'] == details['answer']
        details['sure'] = details['parsed'] != details['unsure_choice']

        dump(details, get_intermediate_file_path(eval_file, '_results', self.PASS_K_DETAIL_FORMAT))

        summary_rows = [self._summarize('Overall', details)]
        for subset in SUBSETS:
            sub = details[details['subset'] == subset]
            if len(sub):
                summary_rows.append(self._summarize(f'subset:{subset}', sub))
        single_img = details[details['num_images'] == 1]
        multi_img = details[details['num_images'] > 1]
        if len(single_img) and len(multi_img):
            summary_rows.append(self._summarize('images:single', single_img))
            summary_rows.append(self._summarize('images:multi', multi_img))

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
