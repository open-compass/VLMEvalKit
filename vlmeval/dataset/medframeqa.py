"""MedFrameQA (EMNLP 2026), https://huggingface.co/datasets/SuhaoYu1020/MedFrameQA.

Multi-image medical VQA benchmark for clinical reasoning (2,851 questions, each
paired with 2 to 5 diagnostic frames across 9 body systems, 43 organs, and 5
imaging modalities). Prompts and deterministic answer parsing follow the authors'
official repository (https://github.com/haojinw0027/MedFrameQA, CC-BY-4.0):
``config/prompt.yaml``, ``src/eval_process.py``, and ``src/openai_inference.py``.
No LLM judge is required.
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

EVAL_SYSTEM_PROMPT = ('Answer the following multiple-choice question. Images are provided. '
                      'The last line of your response should be strictly of the following '
                      "format: 'Answer: $LETTER' (without quotes) where LETTER is one of the "
                      'options. For example, if the correct answer is A, your response should '
                      "be: 'Answer: A'. Think step by step before answering.")

ANSWER_MARKERS = ('Answer:', 'Answer*', 'Final Answer', 'final answer')
_BOXED_RE = re.compile(r'boxed\{([A-Z])\}')
_WORD_LETTER_RE = re.compile(r'\b([A-Z])\b')
_LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'


def add_letter(options):
    """Prefix each option string with its letter label (``A. ...``)."""
    return [f'{_LETTERS[i]}. {opt}' for i, opt in enumerate(options)]


def build_medframeqa_prompt(question, options):
    """Build the user prompt following ``config/prompt.yaml`` and ``src/eval_process.py``."""
    formatted_options = '\n'.join(add_letter(options))
    return f'Question:{question} \n\nOptions:\n{formatted_options}'


def parse_multi_choice_response(response, all_choices, index2ans):
    """Parse a predicted choice letter following ``src/eval_process.py``."""
    if response is None or (isinstance(response, float) and pd.isna(response)):
        return ''
    text = str(response)
    if not text.strip():
        return ''

    valid_set = set(all_choices)
    for match in _BOXED_RE.findall(text):
        if match in valid_set:
            return match

    answer_str = ''
    for marker in ANSWER_MARKERS:
        last_pos = text.rfind(marker)
        if last_pos != -1:
            answer_str = text[last_pos + len(marker):].strip()
            break

    if answer_str:
        word_matches = [m for m in _WORD_LETTER_RE.findall(answer_str) if m in valid_set]
        if word_matches:
            return word_matches[0]
        matching_options = [opt for opt in all_choices if opt in answer_str]
        if matching_options:
            option_positions = [(opt, answer_str.find(opt)) for opt in matching_options]
            valid_positions = [(opt, pos) for opt, pos in option_positions if pos != -1]
            if valid_positions:
                return min(valid_positions, key=lambda x: x[1])[0]
            return matching_options[0]

    cleaned = text
    for char in (',', '.', '!', '?', ';', ':', "'"):
        cleaned = cleaned.strip(char)
    padded = ' ' + cleaned + ' '

    index_ans = True
    ans_with_brack = False
    candidates = []
    for choice in all_choices:
        if f'({choice})' in padded:
            candidates.append(choice)
            ans_with_brack = True

    if not candidates:
        for choice in all_choices:
            if f'{choice}.' in padded:
                candidates.append(choice)

    if not candidates and len(padded.split()) > 5:
        padded_lower = padded.lower()
        for idx, ans in index2ans.items():
            if ans and ans.lower() in padded_lower:
                candidates.append(idx)
                index_ans = False

    if not candidates:
        bare = cleaned.strip().upper()
        if bare in valid_set:
            return bare
        return ''

    if len(candidates) == 1:
        return candidates[0]

    start_indexes = []
    if index_ans:
        if ans_with_brack:
            for can in candidates:
                start_indexes.append(padded.rfind(f'({can})'))
        else:
            for can in candidates:
                start_indexes.append(padded.rfind(f'{can}.'))
    else:
        padded_lower = padded.lower()
        for can in candidates:
            start_indexes.append(padded_lower.rfind(index2ans[can].lower()))
    best_idx = max(range(len(candidates)), key=lambda i: start_indexes[i])
    return candidates[best_idx]


def _write_bytes_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.stem}.{os.getpid()}.tmp')
    tmp.write_bytes(data)
    tmp.replace(path)


class MedFrameQA(ImageBaseDataset):
    """2,851 multi-image medical VQA questions for clinical reasoning (EMNLP 2026)."""

    TYPE = 'MCQ'
    MODALITY = 'IMAGE'
    force_use_dataset_prompt = True
    PASS_K_HIT_COL = 'hit'
    PASS_K_DETAIL_FORMAT = 'tsv'
    REPO_ID = 'SuhaoYu1020/MedFrameQA'
    REVISION = '96083ae9405b2fdb687005c65902f2ee3d7c9f12'
    PARQUET_FILES = tuple(f'data/MedFrameQA_full_with_images_part{i}.parquet' for i in range(1, 7))
    N_QUESTIONS = 2851
    DATASET_URL = {'MedFrameQA': ''}
    DATASET_MD5 = {'MedFrameQA': None}

    @classmethod
    def supported_datasets(cls):
        return ['MedFrameQA']

    def load_data(self, dataset):
        self.img_root = str(Path(LMUDataRoot()) / 'images' / 'MedFrameQA')
        self._part_paths = []
        self._rg_offsets = []
        self._row_loc = {}

        rows = []
        global_pos = 0
        meta_cols = [
            'question_id',
            'system',
            'organ',
            'keyword',
            'modality',
            'video_id',
            'question',
            'options',
            'correct_answer',
            'image_url',
        ]
        for part_idx, filename in enumerate(self.PARQUET_FILES):
            path = hf_hub_download(
                self.REPO_ID,
                filename,
                repo_type='dataset',
                revision=self.REVISION,
            )
            self._part_paths.append(path)
            pf = pq.ParquetFile(path)
            offsets = [0]
            for rg_idx in range(pf.num_row_groups):
                offsets.append(offsets[-1] + pf.metadata.row_group(rg_idx).num_rows)
            self._rg_offsets.append(offsets)

            table = pq.read_table(path, columns=meta_cols)
            records = table.to_pylist()
            for local_pos, item in enumerate(records):
                n_frames = len(item['image_url'])
                img_paths = [f'{global_pos}_{k}.jpg' for k in range(1, n_frames + 1)]
                for rel_path in img_paths:
                    self._row_loc[rel_path] = (part_idx, local_pos)
                rows.append({
                    'index': str(item['question_id']),
                    'question': str(item['question']),
                    'options': json.dumps(list(item['options']), ensure_ascii=False),
                    'answer': str(item['correct_answer']).strip().upper(),
                    'system': str(item['system']),
                    'organ': str(item['organ']),
                    'modality': str(item['modality']),
                    'num_frames': int(n_frames),
                    'image_path': img_paths,
                })
                global_pos += 1

        if len(rows) != self.N_QUESTIONS:
            raise ValueError(f'MedFrameQA: expected {self.N_QUESTIONS} questions, found {len(rows)}')
        return pd.DataFrame(rows)

    def _extract_row_group(self, part_idx, rg_idx):
        pf = pq.ParquetFile(self._part_paths[part_idx])
        img_cols = [f'image_{k}' for k in range(1, 6)]
        table = pf.read_row_group(rg_idx, columns=img_cols)
        part_base = sum(self._rg_offsets[p][-1] for p in range(part_idx))
        rg_start = self._rg_offsets[part_idx][rg_idx]
        col_data = [table[c].to_pylist() for c in img_cols]
        root = Path(self.img_root)

        for offset in range(table.num_rows):
            global_pos = part_base + rg_start + offset
            frame_idx = 0
            for col in col_data:
                img_obj = col[offset]
                if img_obj is None:
                    continue
                img_bytes = img_obj.get('bytes') if isinstance(img_obj, dict) else None
                if not img_bytes:
                    continue
                frame_idx += 1
                target = root / f'{global_pos}_{frame_idx}.jpg'
                if not target.is_file():
                    _write_bytes_atomic(target, img_bytes)

    def dump_image(self, line):
        rel_paths = toliststr(line['image_path'])
        root = Path(self.img_root)
        abs_paths = []
        for rel_path in rel_paths:
            target = root / rel_path
            if not target.is_file():
                part_idx, local_pos = self._row_loc[rel_path]
                rg_idx = bisect.bisect_right(self._rg_offsets[part_idx], local_pos) - 1
                self._extract_row_group(part_idx, rg_idx)
            if not target.is_file():
                raise FileNotFoundError(f'MedFrameQA image missing after extraction: {target}')
            abs_paths.append(str(target))
        return abs_paths

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        options = json.loads(line['options'])
        user_prompt = build_medframeqa_prompt(line['question'], options)
        image_paths = self.dump_image(line)
        # Official openai_inference.py sends system prompt, then user text, then frames in order.
        msgs = [
            dict(role='system', type='text', value=EVAL_SYSTEM_PROMPT),
            dict(type='text', value=user_prompt),
        ]
        msgs.extend(dict(type='image', value=p) for p in image_paths)
        return msgs

    @staticmethod
    def _accuracy(hits):
        return 100.0 * sum(hits) / len(hits) if hits else float('nan')

    def evaluate(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        meta = self.data.set_index(self.data['index'].astype(str))
        records = []
        for _, row in data.iterrows():
            item = meta.loc[str(row['index'])]
            options = json.loads(item['options'])
            all_choices = [_LETTERS[i] for i in range(len(options))]
            index2ans = {_LETTERS[i]: opt for i, opt in enumerate(options)}
            parsed = parse_multi_choice_response(row.get('prediction', ''), all_choices, index2ans)
            answer = str(item['answer']).strip().upper()
            records.append({
                'answer': answer,
                'parsed': parsed,
                'hit': parsed == answer,
                'system': item['system'],
                'organ': item['organ'],
                'modality': item['modality'],
                'num_frames': int(item['num_frames']),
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
        for system in sorted(details['system'].dropna().unique()):
            subset = details[details['system'] == system]
            rows.append({
                'Category': f'System/{system}',
                'N': len(subset),
                'Correct': int(subset['hit'].sum()),
                'Accuracy': self._accuracy(subset['hit'].tolist()),
            })
        for modality in sorted(details['modality'].dropna().unique()):
            subset = details[details['modality'] == modality]
            rows.append({
                'Category': f'Modality/{modality}',
                'N': len(subset),
                'Correct': int(subset['hit'].sum()),
                'Accuracy': self._accuracy(subset['hit'].tolist()),
            })
        for n_frames in sorted(details['num_frames'].dropna().unique()):
            subset = details[details['num_frames'] == n_frames]
            rows.append({
                'Category': f'Frames/{int(n_frames)}',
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
