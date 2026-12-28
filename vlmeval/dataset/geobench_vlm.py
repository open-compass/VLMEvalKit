"""GEOBench-VLM (ICCV 2025), https://huggingface.co/datasets/aialliance/GEOBench-VLM.

Geospatial vision-language multiple-choice benchmark (Single-image split, 3,211 questions)
from The AI Alliance (https://github.com/The-AI-Alliance/GEO-Bench-VLM). Prompts, answer
parsing, and 5-prompt majority-vote scoring follow ``eval_geobenchvlm/qwen_cls_single.py``
and ``eval_geobenchvlm/score_single.py``. No LLM judge is needed.
"""

import io
import os
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load
from vlmeval.smp.status_report import flatten_summary_metrics, is_number
from .image_base import ImageBaseDataset

OPTIONS = ('A', 'B', 'C', 'D', 'E')
N_PROMPTS = 5
INVALID = 'INVALID'

MCQ_PROMPT_PREFIX = ('For the given the Multiple Choice Question Answer below, analyze the question and answer '
                     'strictly from one of the options below. Strictly answer the choice only. No additional text. '
                     'Provide only the letter (A., B., C., D. or E.) corresponding to the correct answer for the '
                     'multiple-choice question given.')


def extract_first_english_character(text):
    """Official ``score_single.py`` rule: first ASCII English letter, uppercased."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ''
    match = re.search(r'[a-zA-Z]', str(text))
    return match.group(0).upper() if match else ''


def parse_answer(answer):
    """Official ``score_single.py`` rule: first English letter in ``A``-``E``, else ``INVALID``."""
    if isinstance(answer, (list, tuple)):
        answer = answer[0] if answer else ''
    char = extract_first_english_character(answer)
    return char if char and char in OPTIONS else INVALID


def majority_vote(answers, rng):
    """Official ``score_single.py`` majority vote with seeded deterministic tie-breaking."""
    counts = Counter(answers)
    top = max(counts.values())
    return rng.choice(sorted(ans for ans, count in counts.items() if count == top))


def _coerce_prompts(prompts_value):
    if isinstance(prompts_value, np.ndarray):
        items = prompts_value.tolist()
    elif isinstance(prompts_value, (list, tuple)):
        items = list(prompts_value)
    elif prompts_value is None or (isinstance(prompts_value, float) and np.isnan(prompts_value)):
        items = []
    else:
        items = [str(prompts_value)]
    return [str(p).strip() for p in items if p is not None and str(p).strip()]


def _save_image_bytes(image_obj, path):
    """Decode and cache a parquet image entry under ``path`` if not already present."""
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.stem}.{os.getpid()}.tmp{path.suffix}')
    if isinstance(image_obj, dict) and image_obj.get('bytes') is not None:
        with Image.open(io.BytesIO(image_obj['bytes'])) as img:
            img.convert('RGB').save(tmp, format='PNG')
    elif isinstance(image_obj, Image.Image):
        image_obj.convert('RGB').save(tmp, format='PNG')
    elif isinstance(image_obj, (bytes, bytearray)):
        with Image.open(io.BytesIO(image_obj)) as img:
            img.convert('RGB').save(tmp, format='PNG')
    else:
        raise TypeError(f'Unsupported image entry type: {type(image_obj)}')
    tmp.replace(path)


class GEOBenchVLM(ImageBaseDataset):
    """GEOBench-VLM single-image geospatial MCQ benchmark (3,211 questions, 5 prompts each)."""

    TYPE = 'MCQ'
    MODALITY = 'IMAGE'
    force_use_dataset_prompt = True
    PASS_K_HIT_COL = 'hit'
    PASS_K_DETAIL_FORMAT = 'tsv'
    REPO_ID = 'aialliance/GEOBench-VLM'
    REVISION = 'b3485fe4971213ee13f91960638ddc5c4a098e70'
    PARQUET_FILE = 'Single.parquet'
    MODES = {
        'GEOBench_VLM_Single': N_PROMPTS,
        'GEOBench_VLM_Single_1Prompt': 1,
    }

    @classmethod
    def supported_datasets(cls):
        return list(cls.MODES)

    def _download_parquet(self):
        return hf_hub_download(
            repo_id=self.REPO_ID,
            filename=self.PARQUET_FILE,
            repo_type='dataset',
            revision=self.REVISION,
        )

    def load_data(self, dataset):
        if dataset not in self.MODES:
            raise ValueError(f'Unknown GEOBench-VLM dataset: {dataset}')
        self.num_prompts = self.MODES[dataset]
        self.img_root = str(Path(LMUDataRoot()) / 'images' / 'GEOBench_VLM')
        raw_df = pd.read_parquet(self._download_parquet())

        rows = []
        for row_idx, row in raw_df.iterrows():
            qid = int(row['question_id'])
            raw_name = str(row.get('image_name') or row.get('image_path') or f'{qid}.png')
            safe_name = Path(raw_name).name
            if not safe_name.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                safe_name = f'{safe_name}.png'
            img_name = f'{qid}_{safe_name}'
            _save_image_bytes(row['image'], Path(self.img_root) / img_name)

            prompts = _coerce_prompts(row['prompts'])[:self.num_prompts]
            if not prompts:
                raise ValueError(f'GEOBench-VLM question_id={qid} (row {row_idx}) has no prompts')

            cls_desc = '' if pd.isna(row.get('cls_description')) else str(row['cls_description']).strip()
            options_str = '' if pd.isna(row.get('options')) else str(row['options']).strip()
            gt_option = str(row['ground_truth_option']).strip()
            answer = extract_first_english_character(gt_option)
            task = str(row['task']).strip()

            for p_idx, prompt_text in enumerate(prompts):
                index_val = f'{qid}_{p_idx}' if self.num_prompts > 1 else str(qid)
                rows.append({
                    'index': index_val,
                    'question_id': qid,
                    'prompt_idx': p_idx,
                    'question': prompt_text,
                    'cls_description': cls_desc,
                    'options': options_str,
                    'ground_truth_option': gt_option,
                    'answer': answer,
                    'category': task,
                    'image_path': img_name,
                })
        return pd.DataFrame(rows)

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        cls_desc = '' if pd.isna(line.get('cls_description')) else str(line['cls_description']).strip()
        header = f'{MCQ_PROMPT_PREFIX} {cls_desc}' if cls_desc else MCQ_PROMPT_PREFIX
        prompt = f"{header}\n{line['question']}\nOptions: {line['options']}"
        return [
            dict(type='image', value=self.dump_image(line)[0]),
            dict(type='text', value=prompt),
        ]

    def evaluate(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        if 'prediction' not in data:
            raise ValueError('GEOBench-VLM predictions must include a prediction column')
        seed = int(judge_kwargs.get('seed', 0))
        meta = self.data.set_index(self.data['index'].astype(str))

        parsed_list = []
        qids = []
        prompt_indices = []
        answers = []
        tasks = []
        for _, row in data.iterrows():
            item = meta.loc[str(row['index'])]
            parsed_list.append(parse_answer(row['prediction']))
            qids.append(int(item['question_id']))
            prompt_indices.append(int(item['prompt_idx']))
            answers.append(str(item['answer']).strip().upper())
            tasks.append(str(item['category']))

        details = data.copy().reset_index(drop=True)
        details['question_id'] = qids
        details['prompt_idx'] = prompt_indices
        details['parsed'] = parsed_list
        details['answer'] = answers
        details['task'] = tasks
        details['hit'] = details['parsed'] == details['answer']

        if self.num_prompts > 1:
            # Official score_single.py aggregation: 5-prompt majority vote per question_id.
            rng = random.Random(seed)
            q_records = []
            grouped = {}
            for _, row in details.sort_values(['question_id', 'prompt_idx']).iterrows():
                grouped.setdefault(int(row['question_id']), []).append(row)

            seen_qids = []
            for _, row in self.data.drop_duplicates('question_id').iterrows():
                qid = int(row['question_id'])
                seen_qids.append(qid)
                rows_q = grouped.get(qid, [])
                ans_seq = [r['parsed'] for r in rows_q[:N_PROMPTS]]
                ans_seq += [INVALID] * (N_PROMPTS - len(ans_seq))
                voted = majority_vote(ans_seq, rng)
                gt = str(row['answer']).strip().upper()
                q_records.append({
                    'question_id': qid,
                    'task': str(row['category']),
                    'answer': gt,
                    'voted': voted,
                    'correct': voted == gt,
                })
            q_df = pd.DataFrame(q_records)
            voted_map = q_df.set_index('question_id')['voted'].to_dict()
            corr_map = q_df.set_index('question_id')['correct'].to_dict()
            details['majority_pred'] = details['question_id'].map(voted_map)
            details['majority_hit'] = details['question_id'].map(corr_map)
        else:
            q_df = pd.DataFrame({
                'question_id': details['question_id'],
                'task': details['task'],
                'answer': details['answer'],
                'voted': details['parsed'],
                'correct': details['hit'],
            })

        dump(details, get_intermediate_file_path(eval_file, '_results', self.PASS_K_DETAIL_FORMAT))

        task_rows = []
        for task in sorted(q_df['task'].unique()):
            sub = q_df[q_df['task'] == task]
            task_rows.append({
                'Task': task,
                'N': len(sub),
                'Accuracy': round(100.0 * float(sub['correct'].mean()), 4),
            })

        macro_avg = float(np.mean([r['Accuracy'] for r in task_rows])) if task_rows else float('nan')
        micro_avg = 100.0 * float(q_df['correct'].mean()) if len(q_df) else float('nan')
        summary_rows = [
            {
                'Task': 'Average',
                'N': len(q_df),
                'Accuracy': round(macro_avg, 4)
            },
            {
                'Task': 'Overall',
                'N': len(q_df),
                'Accuracy': round(micro_avg, 4)
            },
        ] + task_rows
        summary = pd.DataFrame(summary_rows)
        dump(summary, get_intermediate_file_path(eval_file, '_acc', 'csv'))
        return summary

    @classmethod
    def report_primary_metric(cls, metrics):
        if isinstance(metrics, pd.DataFrame):
            metrics = flatten_summary_metrics(metrics)
        key = 'Task=Average|Accuracy'
        if isinstance(metrics, dict) and is_number(metrics.get(key)):
            return {key: float(metrics[key])}
        return super().report_primary_metric(metrics)
