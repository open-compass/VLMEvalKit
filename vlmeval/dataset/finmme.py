"""FinMME (ACL 2025), https://huggingface.co/datasets/luojunyu/FinMME.

Financial multi-modal reasoning benchmark (11,099 questions across single-choice,
multiple-choice, and numerical tasks). Prompts, answer extraction, normalization,
and deterministic scoring follow the authors' official evaluation script
(https://github.com/luo-junyu/FinMME, MIT License): ``eval.py``. No LLM judge is needed.
"""

import bisect
import math
import os
import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load
from vlmeval.smp.status_report import flatten_summary_metrics, is_number
from .image_base import ImageBaseDataset

INSTRUCTIONS = {
    'single_choice': ('Please answer this single choice question about the image. '
                      'The caption of the image is {verified_caption}. '
                      'The related sentences are {related_sentences}.\n '
                      'Please answer the question directly. The answer MUST be of the '
                      "following format: 'Answer: $ANSWER' (without quotes) where $ANSWER "
                      'is the answer to the problem (the single letter of the correct '
                      'answer, A, B, C, D, etc.).'),
    'multiple_choice': ('Please answer this multiple choice question about the image. '
                        'The caption of the image is {verified_caption}. '
                        'The related sentences are {related_sentences}.\n '
                        'Please answer the question directly. The answer MUST be of the '
                        "following format: 'Answer: $ANSWER' (without quotes) where $ANSWER "
                        'is the answer to the problem (the letter(s) of the correct '
                        "answer(s), split by ',')."),
    'numerical': ('Please answer this numerical question about the image. '
                  'The unit of the answer is {unit}. '
                  'The caption of the image is {verified_caption}. '
                  'The related sentences are {related_sentences}.\n '
                  'Please answer the question directly.  The answer MUST be of the '
                  "following format: 'Answer: $ANSWER' (without quotes) where $ANSWER "
                  'is the answer to the problem (digit number only, without unit or '
                  'any other text).'),
}

QUESTION_TYPES = ('single_choice', 'multiple_choice', 'numerical')
CHOICE_LETTERS = frozenset('ABCDEFGHIJKLMN')
_ANSWER_RE = re.compile(r'(?i)Answer\s*:\s*([^\s\n]+)')


def build_finmme_prompt(
    question,
    question_type,
    options='',
    unit='',
    verified_caption='',
    related_sentences='',
):
    """Build the exact prompt string from ``luo-junyu/FinMME/eval.py``."""
    if question_type not in INSTRUCTIONS:
        raise ValueError(f'Unknown FinMME question_type: {question_type!r}')
    if question_type == 'numerical':
        prompt = INSTRUCTIONS[question_type].format(
            unit=unit,
            verified_caption=verified_caption,
            related_sentences=related_sentences,
        )
        prompt += f'\nQuestion: {question}'
    else:
        prompt = INSTRUCTIONS[question_type].format(
            verified_caption=verified_caption,
            related_sentences=related_sentences,
        )
        prompt += f'\nQuestion: {question}'
        if options:
            prompt += f'\nOptions: {options}'
    return prompt


def extract_result(response):
    """Extract the token after ``Answer:`` (matches ``eval.py:extract_result``)."""
    if not response:
        return ''
    match = _ANSWER_RE.search(str(response))
    return match.group(1) if match else ''


def normalize_response(response):
    """Strip markdown and LaTeX wrappers (matches ``eval.py:normalize_response``)."""
    return (str(response).replace('**', '').replace(':', '').replace('$\\boxed{', '').replace('}$', '').replace(
        '\\$', '').replace('$', '').replace('{', '').replace('\\boxed', ''))


def check_answer(question_type, answer, model_answer, tolerance=0.0):
    """Score one FinMME prediction deterministically (matches ``eval.py:check_answer``)."""
    correct_answer = '' if answer is None or pd.isna(answer) else str(answer)
    raw_pred = '' if model_answer is None or pd.isna(model_answer) else str(model_answer)
    pred_answer = normalize_response(extract_result(raw_pred))

    if question_type == 'numerical':
        try:
            model_value = float(''.join(c for c in pred_answer if c.isdigit() or c in '.-'))
            correct_value = float(''.join(c for c in correct_answer if c.isdigit() or c in '.-'))
            tol = 0.0 if tolerance is None or pd.isna(tolerance) else float(tolerance)
            if math.isnan(tol):
                tol = 0.0
            return abs(model_value - correct_value) <= tol, pred_answer
        except (ValueError, TypeError):
            return False, pred_answer

    model_answers = {c for c in pred_answer.upper() if c in CHOICE_LETTERS}
    correct_answers = {c for c in correct_answer.upper() if c in CHOICE_LETTERS}
    return model_answers == correct_answers, pred_answer


def _write_bytes_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.stem}.{os.getpid()}.tmp')
    tmp.write_bytes(data)
    tmp.replace(path)


class FinMME(ImageBaseDataset):
    """11,099 financial multimodal reasoning questions across single-choice, multiple-choice,
    and numerical tasks (ACL 2025)."""

    TYPE = 'VQA'
    MODALITY = 'IMAGE'
    force_use_dataset_prompt = True
    PASS_K_HIT_COL = 'hit'
    PASS_K_DETAIL_FORMAT = 'tsv'
    REPO_ID = 'luojunyu/FinMME'
    REVISION = '048760c9bf33081ac8574028748bc218956f19eb'
    PARQUET_FILE = 'data/train-00000-of-00001.parquet'
    N_QUESTIONS = 11099
    DATASET_URL = {'FinMME': ''}
    DATASET_MD5 = {'FinMME': None}

    @classmethod
    def supported_datasets(cls):
        return ['FinMME']

    def load_data(self, dataset):
        self.img_root = str(Path(LMUDataRoot()) / 'images' / 'FinMME')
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

        cols = [
            'id',
            'question_text',
            'question_type',
            'options',
            'answer',
            'unit',
            'tolerance',
            'verified_caption',
            'related_sentences',
        ]
        raw = pq.read_table(parquet_path, columns=cols).to_pandas()
        if len(raw) != self.N_QUESTIONS:
            raise ValueError(f'FinMME: expected {self.N_QUESTIONS} questions, found {len(raw)}')

        rows = []
        self._row_pos = {}
        for pos, item in enumerate(raw.to_dict('records')):
            idx = int(item['id'])
            img_name = f'{idx}.png'
            self._row_pos[img_name] = pos
            tol = item.get('tolerance')
            tol_val = 0.0 if tol is None or pd.isna(tol) else float(tol)
            rows.append({
                'index':
                idx,
                'question':
                '' if pd.isna(item['question_text']) else str(item['question_text']),
                'question_type':
                str(item['question_type']),
                'options':
                '' if pd.isna(item['options']) else str(item['options']),
                'answer':
                '' if pd.isna(item['answer']) else str(item['answer']),
                'unit':
                '' if pd.isna(item['unit']) else str(item['unit']),
                'tolerance':
                tol_val,
                'verified_caption': ('' if pd.isna(item['verified_caption']) else str(item['verified_caption'])),
                'related_sentences': ('' if pd.isna(item['related_sentences']) else str(item['related_sentences'])),
                'image_path':
                img_name,
            })
        return pd.DataFrame(rows)

    def _extract_row_group(self, rg_idx):
        pf = pq.ParquetFile(self._parquet_path)
        table = pf.read_row_group(rg_idx, columns=['id', 'image'])
        ids = table['id'].to_pylist()
        images = table['image'].to_pylist()
        root = Path(self.img_root)
        for sample_id, img_obj in zip(ids, images):
            target = root / f'{int(sample_id)}.png'
            if target.is_file():
                continue
            img_bytes = img_obj.get('bytes') if isinstance(img_obj, dict) else None
            if not img_bytes:
                raise RuntimeError(f'FinMME sample {sample_id} has no image bytes.')
            _write_bytes_atomic(target, img_bytes)

    def dump_image(self, line):
        img_name = line['image_path']
        path = Path(self.img_root) / img_name
        if not path.is_file():
            pos = self._row_pos[img_name]
            rg_idx = bisect.bisect_right(self._rg_offsets, pos) - 1
            self._extract_row_group(rg_idx)
        return [str(path)]

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        prompt = build_finmme_prompt(
            question=line['question'],
            question_type=line['question_type'],
            options='' if pd.isna(line.get('options')) else str(line['options']),
            unit='' if pd.isna(line.get('unit')) else str(line['unit']),
            verified_caption=('' if pd.isna(line.get('verified_caption')) else str(line['verified_caption'])),
            related_sentences=('' if pd.isna(line.get('related_sentences')) else str(line['related_sentences'])),
        )
        # Official eval.py sends the text before the image.
        return [
            dict(type='text', value=prompt),
            dict(type='image', value=self.dump_image(line)[0]),
        ]

    @staticmethod
    def _accuracy(hits):
        return 100.0 * sum(hits) / len(hits) if hits else float('nan')

    def evaluate(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        meta = self.data.set_index(self.data['index'].astype(str))
        records = []
        for _, row in data.iterrows():
            item = meta.loc[str(row['index'])]
            hit, parsed = check_answer(
                question_type=item['question_type'],
                answer=item['answer'],
                model_answer=row.get('prediction', ''),
                tolerance=item['tolerance'],
            )
            records.append({
                'question_type': item['question_type'],
                'answer': item['answer'],
                'parsed': parsed,
                'hit': bool(hit),
            })

        rec_df = pd.DataFrame(records)
        base = data.drop(columns=rec_df.columns, errors='ignore').reset_index(drop=True)
        details = pd.concat([base, rec_df], axis=1)
        dump(details, get_intermediate_file_path(eval_file, '_results', self.PASS_K_DETAIL_FORMAT))

        multi_ans = details[(details['question_type'] == 'multiple_choice')
                            & (details['answer'].astype(str).str.len() > 1)]
        hallucination_rate = (float((~multi_ans['hit']).mean()) if not multi_ans.empty else 0.0)
        overall_acc = self._accuracy(details['hit'].tolist())
        adjusted_score = overall_acc * (1.0 - hallucination_rate)

        rows = [{
            'Category': 'Overall',
            'N': len(details),
            'Accuracy': overall_acc,
            'Hallucination Rate': 100.0 * hallucination_rate,
            'Adjusted Score': adjusted_score,
        }]
        for qtype in QUESTION_TYPES:
            subset = details[details['question_type'] == qtype]
            if not subset.empty:
                rows.append({
                    'Category': qtype,
                    'N': len(subset),
                    'Accuracy': self._accuracy(subset['hit'].tolist()),
                    'Hallucination Rate': float('nan'),
                    'Adjusted Score': float('nan'),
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
