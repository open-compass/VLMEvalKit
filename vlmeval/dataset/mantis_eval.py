"""Mantis-Eval (TMLR 2024), https://huggingface.co/datasets/TIGER-Lab/Mantis-Eval.

Interleaved multi-image reasoning benchmark from TIGER-Lab (217 questions:
200 multi-choice and 17 short-answer, each paired with 2 to 5 images).
Prompt formatting, interleaved ``<image>`` placement, answer extraction, and
deterministic scoring match the authors' official evaluation script
(https://github.com/TIGER-AI-Lab/Mantis, Apache-2.0):
``mantis/benchmark/eval.py``, ``templates/multi-choice.txt``, and
``templates/short-answer.txt``. No LLM judge is required.
"""

import bisect
import json
import os
import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load, toliststr
from vlmeval.smp.status_report import flatten_summary_metrics, is_number
from .image_base import ImageBaseDataset

MULTI_CHOICE_TEMPLATE = ("{question}\nAnswer with the option's letter from the given choices directly.")
SHORT_ANSWER_TEMPLATE = ('Given the images, answer the following short answer vqa question:\n'
                         'Q: {question}\n'
                         'You can first give your analysis, and then give your final answer as "Final Answer:"')

QUESTION_TYPES = ('multi-choice', 'short-answer')
_KNOWN_IMAGE_EXTS = frozenset({'.png', '.jpg', '.jpeg', '.webp', '.gif'})
_ANSWER_PREFIX_RE = re.compile(r'Answer: [A-Z]')


def format_mantis_question(question, question_type, options):
    """Build the templated question string from ``mantis/benchmark/eval.py``."""
    text = str(question)
    if question_type == 'multi-choice':
        option_idx = 'A'
        for option in options:
            opt_str = str(option)
            if not any(marker in opt_str.upper() for marker in (f'{option_idx})', f'{option_idx}:', f'{option_idx}.')):
                text += f'\n ({option_idx}) {opt_str}'
            else:
                text += f'\n {opt_str}'
            option_idx = chr(ord(option_idx) + 1)
        return MULTI_CHOICE_TEMPLATE.format(question=text)
    if question_type == 'short-answer':
        return SHORT_ANSWER_TEMPLATE.format(question=text)
    raise ValueError(f'Unknown MantisEval question_type: {question_type!r}')


def interleave_prompt(question, image_paths):
    """Split ``question`` on ``<image>`` tokens and interleave image messages."""
    text = str(question)
    if text.count('<image>') < len(image_paths):
        text = '<image>' * (len(image_paths) - text.count('<image>')) + text
    parts = text.split('<image>')
    msgs = []
    for idx, chunk in enumerate(parts):
        if chunk.strip('\n ') != '':
            msgs.append(dict(type='text', value=chunk))
        if idx < len(image_paths):
            msgs.append(dict(type='image', value=image_paths[idx]))
    return msgs


def parse_answer(raw_answer):
    """Extract the final answer span (matches ``eval.py:parse_answer``)."""
    raw = '' if raw_answer is None or (isinstance(raw_answer, float) and pd.isna(raw_answer)) else str(raw_answer)
    lower = raw.lower()
    if 'final answer:' in lower:
        return raw[lower.index('final answer:') + len('final answer:'):].strip()
    if 'the answer is' in lower:
        return raw[lower.index('the answer is') + len('the answer is'):].strip()
    if 'answer:' in lower:
        return raw[lower.index('answer:') + len('answer:'):].strip()
    return raw


def get_option(final_answer):
    """Extract the option letter from ``final_answer`` (matches ``eval.py:get_option``)."""
    if _ANSWER_PREFIX_RE.match(final_answer):
        return final_answer[8]
    for ch in final_answer:
        if ch.isalpha():
            return ch.upper()
    return None


def get_prediction(question_type, raw_answer, ref_answer, options):
    """Score one Mantis-Eval prediction deterministically (matches ``eval.py:get_prediction``)."""
    raw = '' if raw_answer is None or (isinstance(raw_answer, float) and pd.isna(raw_answer)) else str(raw_answer)
    answer = parse_answer(raw)
    ref = str(ref_answer).strip('()\n ')

    if question_type == 'multi-choice':
        if len(ref) != 1:
            for ch in ref:
                if ch.isalpha():
                    ref = ch
                    break
        if len(ref) != 1:
            raise ValueError(f'Ref answer is not a single character: {ref!r}')

        selected_option = get_option(answer)
        if selected_option and (ord(selected_option) - ord('A') < len(options)):
            correct = selected_option == ref.upper()
            parsed_answer = selected_option
        else:
            ref_option_idx = ord(ref.upper()) - ord('A')
            if ref_option_idx >= len(options):
                correct = False
            else:
                ref_raw_answer = str(options[ref_option_idx])
                if ref_raw_answer.startswith(ref + '.'):
                    correct = raw.strip() == ref_raw_answer[len(ref + '.'):].strip()
                elif ref_raw_answer.startswith(ref + ':'):
                    correct = raw.strip() == ref_raw_answer[len(ref + ':'):].strip()
                elif ref_raw_answer.startswith('(' + ref + ')'):
                    correct = raw.strip() == ref_raw_answer[len(ref) + 2:].strip()
                else:
                    correct = raw.strip() == ref_raw_answer.strip()
            parsed_answer = raw
    elif question_type == 'short-answer':
        correct = ref.lower() == answer.lower()
        parsed_answer = answer
    else:
        raise ValueError(f'Unknown MantisEval question_type: {question_type!r}')

    return {
        'raw_answer': raw,
        'parsed_answer': parsed_answer,
        'correct': bool(correct),
    }


def _image_ext(path_hint):
    if path_hint:
        suffix = Path(str(path_hint)).suffix.lower()
        if suffix in _KNOWN_IMAGE_EXTS:
            return suffix
    return '.png'


def _write_bytes_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.stem}.{os.getpid()}.tmp')
    tmp.write_bytes(data)
    tmp.replace(path)


class MantisEval(ImageBaseDataset):
    """217 interleaved multi-image reasoning questions (200 multi-choice, 17 short-answer)."""

    TYPE = 'VQA'
    MODALITY = 'IMAGE'
    force_use_dataset_prompt = True
    PASS_K_HIT_COL = 'hit'
    PASS_K_DETAIL_FORMAT = 'tsv'
    REPO_ID = 'TIGER-Lab/Mantis-Eval'
    REVISION = 'a3d92f9eb22c31d8c2d9d5b432c5a0ff1ef6dfd5'
    PARQUET_FILE = 'mantis_eval/test-00000-of-00001.parquet'
    N_QUESTIONS = 217
    DATASET_URL = {'MantisEval': ''}
    DATASET_MD5 = {'MantisEval': None}

    @classmethod
    def supported_datasets(cls):
        return ['MantisEval']

    def load_data(self, dataset):
        self.img_root = str(Path(LMUDataRoot()) / 'images' / 'MantisEval')
        parquet_path = hf_hub_download(
            self.REPO_ID,
            self.PARQUET_FILE,
            repo_type='dataset',
            revision=self.REVISION,
        )
        self._parquet_path = parquet_path

        pf = pq.ParquetFile(parquet_path)
        offsets = [0]
        for rg_idx in range(pf.num_row_groups):
            offsets.append(offsets[-1] + pf.metadata.row_group(rg_idx).num_rows)
        self._rg_offsets = offsets

        meta_cols = ['id', 'question_type', 'question', 'options', 'answer', 'category', 'data_source']
        meta_records = pq.read_table(parquet_path, columns=meta_cols).to_pylist()
        if len(meta_records) != self.N_QUESTIONS:
            raise ValueError(f'MantisEval: expected {self.N_QUESTIONS} questions, found {len(meta_records)}')

        # Read image counts & path hints per row group without holding all bytes in memory.
        rows = []
        self._row_pos = {}
        global_pos = 0
        for rg_idx in range(pf.num_row_groups):
            img_lists = pf.read_row_group(rg_idx, columns=['images'])['images'].to_pylist()
            for imgs in img_lists:
                item = meta_records[global_pos]
                rel_paths = []
                for img_idx, img_obj in enumerate(imgs):
                    ext = _image_ext(img_obj.get('path') if isinstance(img_obj, dict) else None)
                    rel_path = f'{global_pos}_{img_idx}{ext}'
                    rel_paths.append(rel_path)
                    self._row_pos[rel_path] = global_pos
                rows.append({
                    'index': str(item['id']),
                    'question': str(item['question']),
                    'question_type': str(item['question_type']),
                    'options': json.dumps(list(item['options'] or []), ensure_ascii=False),
                    'answer': str(item['answer']),
                    'category': str(item.get('category') or ''),
                    'data_source': str(item.get('data_source') or ''),
                    'image_path': rel_paths,
                })
                global_pos += 1

        return pd.DataFrame(rows)

    def _extract_row_group(self, rg_idx):
        pf = pq.ParquetFile(self._parquet_path)
        rg_start = self._rg_offsets[rg_idx]
        img_lists = pf.read_row_group(rg_idx, columns=['images'])['images'].to_pylist()
        root = Path(self.img_root)
        for offset, imgs in enumerate(img_lists):
            global_pos = rg_start + offset
            for img_idx, img_obj in enumerate(imgs):
                ext = _image_ext(img_obj.get('path') if isinstance(img_obj, dict) else None)
                target = root / f'{global_pos}_{img_idx}{ext}'
                if target.is_file():
                    continue
                img_bytes = img_obj.get('bytes') if isinstance(img_obj, dict) else None
                if not img_bytes:
                    raise RuntimeError(f'MantisEval sample {global_pos} image {img_idx} has no bytes.')
                _write_bytes_atomic(target, img_bytes)

    def dump_image(self, line):
        rel_paths = toliststr(line['image_path'])
        root = Path(self.img_root)
        abs_paths = []
        for rel_path in rel_paths:
            target = root / rel_path
            if not target.is_file():
                pos = self._row_pos[rel_path]
                rg_idx = bisect.bisect_right(self._rg_offsets, pos) - 1
                self._extract_row_group(rg_idx)
            if not target.is_file():
                raise FileNotFoundError(f'MantisEval image missing after extraction: {target}')
            abs_paths.append(str(target))
        return abs_paths

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        options = json.loads(line['options']) if line.get('options') else []
        prompt = format_mantis_question(line['question'], line['question_type'], options)
        image_paths = self.dump_image(line)
        return interleave_prompt(prompt, image_paths)

    @staticmethod
    def _accuracy(hits):
        return 100.0 * sum(hits) / len(hits) if hits else float('nan')

    def evaluate(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        meta = self.data.set_index(self.data['index'].astype(str))
        records = []
        for _, row in data.iterrows():
            item = meta.loc[str(row['index'])]
            options = json.loads(item['options']) if item['options'] else []
            scored = get_prediction(
                question_type=item['question_type'],
                raw_answer=row.get('prediction', ''),
                ref_answer=item['answer'],
                options=options,
            )
            records.append({
                'question_type': item['question_type'],
                'category': item['category'],
                'answer': item['answer'],
                'parsed': scored['parsed_answer'],
                'hit': scored['correct'],
            })

        rec_df = pd.DataFrame(records)
        base = data.drop(columns=rec_df.columns, errors='ignore').reset_index(drop=True)
        details = pd.concat([base, rec_df], axis=1)
        dump(details, get_intermediate_file_path(eval_file, '_results', self.PASS_K_DETAIL_FORMAT))

        rows = [{
            'Category': 'Overall',
            'N': len(details),
            'Correct': int(details['hit'].sum()),
            'Accuracy': self._accuracy(details['hit'].tolist()),
        }]
        for qtype in QUESTION_TYPES:
            subset = details[details['question_type'] == qtype]
            if not subset.empty:
                rows.append({
                    'Category': qtype,
                    'N': len(subset),
                    'Correct': int(subset['hit'].sum()),
                    'Accuracy': self._accuracy(subset['hit'].tolist()),
                })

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
