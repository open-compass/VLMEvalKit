"""VisualWebBench (COLM 2024), https://huggingface.co/datasets/visualwebbench/VisualWebBench.

Multimodal web page understanding and grounding benchmark across seven deterministic tasks:
``web_caption``, ``heading_ocr``, ``webqa``, ``element_ocr``, ``element_ground``,
``action_prediction``, and ``action_ground`` (~1.5K instances from 139 websites). Prompts,
post-processing, and deterministic ROUGE / Accuracy metrics follow the official repository
(https://github.com/VisualWebBench/VisualWebBench). No LLM judge is needed.
"""

import io
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image
from rouge import Rouge

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load
from vlmeval.smp.status_report import flatten_summary_metrics, is_number
from .image_base import ImageBaseDataset

TASKS = (
    'web_caption',
    'heading_ocr',
    'webqa',
    'element_ocr',
    'element_ground',
    'action_prediction',
    'action_ground',
)

TASK_METRIC_NAMES = {
    'web_caption': 'ROUGE-L',
    'heading_ocr': 'ROUGE-L',
    'webqa': 'ROUGE-1 F1',
    'element_ocr': 'ROUGE-L',
    'element_ground': 'Accuracy',
    'action_prediction': 'Accuracy',
    'action_ground': 'Accuracy',
}

SPLITS = {
    'VisualWebBench': TASKS,
    'VisualWebBench_WebCaption': ('web_caption', ),
    'VisualWebBench_HeadingOCR': ('heading_ocr', ),
    'VisualWebBench_WebQA': ('webqa', ),
    'VisualWebBench_ElementOCR': ('element_ocr', ),
    'VisualWebBench_ElementGround': ('element_ground', ),
    'VisualWebBench_ActionPrediction': ('action_prediction', ),
    'VisualWebBench_ActionGround': ('action_ground', ),
}

# Official prompt templates from VisualWebBench/utils/prompts.py.
WEB_CAPTION_PROMPT = ('You are given a screenshot of a webpage. Please generate the meta web description '
                      'information of this webpage, i.e., content attribute in <meta name="description" '
                      'content=""> HTML element.\n\n'
                      'You should use the following format, and do not output any explanation or any other contents:\n'
                      '<meta name="description" content="YOUR ANSWER">\n')

HEADING_OCR_PROMPT = ('You are given a screenshot of a webpage. Please generate the main text within the screenshot, '
                      'which can be regarded as the heading of the webpage.\n\n'
                      'You should directly tell me the main content, and do not output any explanation or any other '
                      'contents.\n')

WEBQA_PROMPT = ('{question}\n'
                'You should directly tell me your answer in the fewest words possible, and do not output any '
                'explanation or any other contents.\n')

ELEMENT_OCR_PROMPT = ('You are given a screenshot of a webpage with a red rectangle bounding box. The '
                      '[x1, y1, x2, y2] coordinates of the bounding box is {bbox_ratio}.\n'
                      'Please perform OCR in the bounding box and recognize the text content within the red '
                      'bounding box.\n\n'
                      'You should use the following format:\n'
                      'The text content within the red bounding box is: <YOUR ANSWER>\n')

ELEMENT_GROUND_PROMPT = ('In this website screenshot, I have labeled IDs for some HTML elements as candicates. Tell me '
                         'which one best matches the description: {element_desc}\n\n'
                         'You should directly tell me your choice in a single uppercase letter, and do not output any '
                         'explanation or any other contents.\n')

ACTION_PREDICTION_PROMPT = (
    'You are given a screenshot of a webpage with a red rectangle bounding box. The '
    '[x1, y1, x2, y2] coordinates of the bounding box is {bbox_ratio}.\n'
    'Please select the best webpage description that matches the new webpage after clicking the '
    'selected element in the bounding box:\n'
    '{choices_text}\n\n'
    'You should directly tell me your choice in a single uppercase letter, and do not output any '
    'explanation or any other contents.\n')

ACTION_GROUND_PROMPT = ('In this website screenshot, I have labeled IDs for some HTML elements as candicates. Tell me '
                        'which one I should click to complete the following task: {instruction}\n\n'
                        'You should directly tell me your choice in a single uppercase letter, and do not output any '
                        'explanation or any other contents.\n')

META_DESC_RE = re.compile(r'<meta\s+name=["\']description["\']\s+content=["\'](.*?)["\']\s*/?>', re.IGNORECASE | re.S)


def postprocess_prediction(text, task_type):
    """Official response post-processing from ``model_adapters/openai_adapter.py``."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ''
    output = str(text).strip()
    if '</think>' in output:
        tail = output.split('</think>')[-1].strip()
        if tail:
            output = tail
    if task_type == 'web_caption':
        matches = META_DESC_RE.findall(output)
        if matches:
            return matches[-1].strip()
        return output
    if task_type == 'element_ocr':
        if ':' in output:
            output = ':'.join(output.split(':')[1:])
            output = output.strip().strip('"').strip("'")
        return output
    return output


def parse_multi_choice_response(response, all_choices):
    """Official ``utils/eval_utils.py`` multiple-choice letter parser."""
    if response is None or (isinstance(response, float) and np.isnan(response)):
        return ''
    text = str(response).strip()
    if '</think>' in text:
        tail = text.split('</think>')[-1].strip()
        if tail:
            text = tail
    if not text:
        return ''
    if len(text) == 1:
        return text.upper()
    if re.match(r'^[A-Z]\.', text):
        return text[0]

    cleaned = text
    for char in (',', '.', '!', '?', ';', ':', "'", '"'):
        cleaned = cleaned.replace(char, '')
    cleaned = f' {cleaned} '

    ans_with_brack = False
    candidates = []
    for choice in all_choices:
        if f'({choice})' in cleaned:
            candidates.append(choice)
            ans_with_brack = True

    if not candidates:
        for choice in all_choices:
            if f' {choice} ' in cleaned:
                candidates.append(choice)

    if not candidates:
        return ''
    if len(candidates) == 1:
        return candidates[0]

    if ans_with_brack:
        positions = [cleaned.rfind(f'({choice})') for choice in candidates]
    else:
        positions = [cleaned.rfind(f' {choice} ') for choice in candidates]
    return candidates[int(np.argmax(positions))]


def _safe_rouge_f1(pred, gold, metric='rouge-l'):
    """Compute single-pair ROUGE F1 (0-1) safely without crashing on empty/symbol strings."""
    pred_s = '' if pred is None else str(pred).strip()
    gold_s = '' if gold is None else str(gold).strip()
    if not pred_s or not gold_s or not re.search(r'[A-Za-z0-9]', pred_s):
        return 0.0
    try:
        scorer = Rouge(metrics=[metric])
        return float(scorer.get_scores([pred_s], [gold_s], avg=True)[metric]['f'])
    except ValueError:
        return 0.0


def _format_choices(options):
    if isinstance(options, np.ndarray):
        options = options.tolist()
    if not isinstance(options, (list, tuple)):
        return str(options)
    lines = []
    for idx, opt in enumerate(options):
        label = chr(ord('A') + idx)
        opt_str = str(opt).strip()
        if re.match(rf'^{label}[\.\):]\s+', opt_str):
            lines.append(opt_str)
        else:
            lines.append(f'{label}. {opt_str}')
    return '\n'.join(lines)


def _format_bbox(bbox):
    if isinstance(bbox, np.ndarray):
        bbox = bbox.tolist()
    if isinstance(bbox, (list, tuple)):
        return [round(float(x), 4) for x in bbox]
    return bbox


def _save_image_bytes(image_obj, path):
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


class VisualWebBench(ImageBaseDataset):
    """VisualWebBench web page understanding and grounding benchmark across seven tasks."""

    TYPE = 'VQA'
    MODALITY = 'IMAGE'
    force_use_dataset_prompt = True
    PASS_K_HIT_COL = 'hit'
    PASS_K_DETAIL_FORMAT = 'tsv'
    REPO_ID = 'visualwebbench/VisualWebBench'
    REVISION = '9dace8acebf210929bd47256d7ded44439377946'

    @classmethod
    def supported_datasets(cls):
        return list(SPLITS)

    def _download_task_parquet(self, task):
        return hf_hub_download(
            repo_id=self.REPO_ID,
            filename=f'{task}/test-00000-of-00001.parquet',
            repo_type='dataset',
            revision=self.REVISION,
        )

    def load_data(self, dataset):
        if dataset not in SPLITS:
            raise ValueError(f'Unknown VisualWebBench dataset: {dataset}')
        self.tasks = SPLITS[dataset]
        self.img_root = str(Path(LMUDataRoot()) / 'images' / 'VisualWebBench')

        rows = []
        for task in self.tasks:
            raw_df = pd.read_parquet(self._download_task_parquet(task))
            for _, row in raw_df.iterrows():
                sample_id = str(row['id']).strip()
                safe_id = re.sub(r'[^A-Za-z0-9_.-]+', '_', sample_id)
                img_rel = f'{task}/{safe_id}.png'
                _save_image_bytes(row['image'], Path(self.img_root) / img_rel)

                if task == 'web_caption':
                    prompt_text = WEB_CAPTION_PROMPT
                    answer_ser = str(row['answer'])
                    num_options = 0
                elif task == 'heading_ocr':
                    prompt_text = HEADING_OCR_PROMPT
                    answer_ser = str(row['answer'])
                    num_options = 0
                elif task == 'webqa':
                    prompt_text = WEBQA_PROMPT.format(question=str(row['question']).strip())
                    ans_val = row['answer']
                    if isinstance(ans_val, np.ndarray):
                        ans_list = [str(x) for x in ans_val.tolist()]
                    elif isinstance(ans_val, (list, tuple)):
                        ans_list = [str(x) for x in ans_val]
                    else:
                        ans_list = [str(ans_val)]
                    answer_ser = json.dumps(ans_list, ensure_ascii=False)
                    num_options = 0
                elif task == 'element_ocr':
                    prompt_text = ELEMENT_OCR_PROMPT.format(bbox_ratio=_format_bbox(row['bbox']))
                    answer_ser = str(row['answer'])
                    num_options = 0
                elif task == 'element_ground':
                    prompt_text = ELEMENT_GROUND_PROMPT.format(element_desc=str(row['elem_desc']).strip())
                    answer_ser = str(int(row['answer']))
                    opts = row.get('options')
                    num_options = len(opts) if opts is not None else 8
                elif task == 'action_prediction':
                    opts = row['options']
                    prompt_text = ACTION_PREDICTION_PROMPT.format(
                        bbox_ratio=_format_bbox(row['bbox']),
                        choices_text=_format_choices(opts),
                    )
                    answer_ser = str(int(row['answer']))
                    num_options = len(opts) if opts is not None else 4
                elif task == 'action_ground':
                    prompt_text = ACTION_GROUND_PROMPT.format(instruction=str(row['instruction']).strip())
                    answer_ser = str(int(row['answer']))
                    opts = row.get('options')
                    num_options = len(opts) if opts is not None else 8
                else:
                    raise ValueError(f'Unsupported task: {task}')

                rows.append({
                    'index': len(rows),
                    'sample_id': sample_id,
                    'task_type': task,
                    'website': '' if pd.isna(row.get('website')) else str(row['website']).strip(),
                    'question': prompt_text,
                    'answer': answer_ser,
                    'num_options': int(num_options),
                    'image_path': img_rel,
                })
        return pd.DataFrame(rows)

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        return [
            dict(type='image', value=self.dump_image(line)[0]),
            dict(type='text', value=str(line['question'])),
        ]

    @staticmethod
    def _score_item(task, prediction, answer, num_options):
        cleaned = postprocess_prediction(prediction, task)
        if task in ('web_caption', 'heading_ocr'):
            return cleaned, _safe_rouge_f1(cleaned, answer, metric='rouge-l')
        if task == 'element_ocr':
            if len(cleaned) <= 1:
                return cleaned, 0.0
            return cleaned, _safe_rouge_f1(cleaned, answer, metric='rouge-l')
        if task == 'webqa':
            golds = json.loads(answer)
            best = max((_safe_rouge_f1(cleaned, g, metric='rouge-1') for g in golds), default=0.0)
            return cleaned, best
        if task in ('element_ground', 'action_prediction', 'action_ground'):
            n_choices = max(int(num_options), 8)
            choices = [chr(ord('A') + i) for i in range(min(n_choices, 26))]
            letter = parse_multi_choice_response(cleaned, choices)
            pred_idx = ord(letter) - ord('A') if len(letter) == 1 and 'A' <= letter <= 'Z' else -1
            return letter, float(pred_idx == int(answer))
        raise ValueError(f'Unsupported task: {task}')

    def evaluate(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        if 'prediction' not in data:
            raise ValueError('VisualWebBench predictions must include a prediction column')
        meta = self.data.set_index(self.data['index'].astype(str))

        parsed_vals = []
        scores = []
        task_types = []
        answers = []
        for _, row in data.iterrows():
            item = meta.loc[str(row['index'])]
            task = str(item['task_type'])
            ans = str(item['answer'])
            n_opt = int(item['num_options'])
            parsed, val = self._score_item(task, row['prediction'], ans, n_opt)
            parsed_vals.append(parsed)
            scores.append(val)
            task_types.append(task)
            answers.append(ans)

        details = data.copy().reset_index(drop=True)
        details['task_type'] = task_types
        details['answer'] = answers
        details['parsed'] = parsed_vals
        details['score'] = scores
        details['hit'] = [
            bool(s == 1.0) if t in ('element_ground', 'action_prediction', 'action_ground') else bool(s >= 0.5)
            for t, s in zip(task_types, scores)
        ]

        dump(details, get_intermediate_file_path(eval_file, '_results', self.PASS_K_DETAIL_FORMAT))

        task_rows = []
        for task in TASKS:
            sub = details[details['task_type'] == task]
            if len(sub):
                task_rows.append({
                    'Task': task,
                    'Metric': TASK_METRIC_NAMES[task],
                    'N': len(sub),
                    'Score': round(100.0 * float(sub['score'].mean()), 4),
                })

        overall_score = float(np.mean([r['Score'] for r in task_rows])) if task_rows else float('nan')
        summary = pd.DataFrame([{
            'Task': 'Overall',
            'Metric': 'MacroAvg',
            'N': len(details),
            'Score': round(overall_score, 4)
        }] + task_rows)
        dump(summary, get_intermediate_file_path(eval_file, '_acc', 'csv'))
        return summary

    @classmethod
    def report_primary_metric(cls, metrics):
        if isinstance(metrics, pd.DataFrame):
            metrics = flatten_summary_metrics(metrics)
        if isinstance(metrics, dict):
            for key in ('Task=Overall|Metric=MacroAvg|Score', 'Task=Overall|Score'):
                if is_number(metrics.get(key)):
                    return {key: float(metrics[key])}
        return super().report_primary_metric(metrics)
