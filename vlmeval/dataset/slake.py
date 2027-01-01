"""SLAKE: bilingual medical visual question answering (Liu et al., ISBI 2021).

Paper: https://arxiv.org/abs/2102.09542
Data:  https://huggingface.co/datasets/BoKelvin/SLAKE (CC-BY-4.0)

Loads annotations and images directly from the pinned official Hugging Face release into
``LMUData/images/SLAKE`` with deterministic closed/open scoring (no LLM judge).
"""

import json
import numbers
import os
import os.path as osp
import re
import string
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load
from vlmeval.smp.status_report import flatten_summary_metrics, is_number
from .image_base import ImageBaseDataset
from .utils.yorn import YOrN_Extraction

EN_PROMPT_SUFFIX = '\nAnswer the question using a single word or phrase.'
ZH_PROMPT_SUFFIX = '\n请用一个词或短语回答问题。'

_ARTICLES = {'a', 'an', 'the'}
_ZH_BOTH = ('是或否', '是不是', '是否')
_ZH_ABNORMAL = ('不正常', '不健康', '有异常', '存在异常', '异常')
_ZH_NORMAL = ('正常', '健康')
_ZH_YES = ('是的', '包含', '可以', '存在', '有', '是')
_ZH_NO = ('不包含', '不可以', '不存在', '不是', '没有', '不能', '不会')
_ZH_NO_ABNORMAL_RE = r'(?:没有|未见|无|不是|不存在)(?:任何|明显)?异常'
_ZH_CUE_RE = re.compile('|'.join([
    _ZH_NO_ABNORMAL_RE,
    *_ZH_BOTH,
    *_ZH_NO,
    *_ZH_ABNORMAL,
    *_ZH_YES[:-1],
    *_ZH_NORMAL,
    r'(?<![\u4e00-\u9fff])(?:是|否|不)(?![\u4e00-\u9fff])',
    r'无(?!法)',
]))
_PUNCT_TABLE = str.maketrans({ch: ' ' for ch in string.punctuation + '！？｡。＂＃＄％＆＇（）＊＋，－／：；＜＝＞＠［＼］＾＿｀｛｜｝～、，。；：《》？【】（）'})
_THINK_CLOSE_RE = re.compile(r'</think>', re.IGNORECASE)
_LATEX_TEXT_RE = re.compile(r'\\(?:text|textbf|textrm|mathrm|mathbf)\s*\{(.*)\}', re.DOTALL)
_WRAPPED_PAREN_RE = re.compile(r'(?:\(([^()（）]+)\)|（([^()（）]+)）)[.。]?')
_INLINE_PAREN_RE = re.compile(r'\([^)]*\)|（[^）]*）')
_TOKEN_RE = re.compile(r'[a-z0-9]+|[\u4e00-\u9fff]')


def _strip_thinking_and_boxed(text):
    parts = _THINK_CLOSE_RE.split(text)
    text = (parts[-1] if len(parts) > 1 else text).strip()
    idx = text.rfind(r'\boxed{')
    if idx == -1:
        return text
    start = idx + len(r'\boxed{')
    depth = 1
    for pos in range(start, len(text)):
        if text[pos] == '{':
            depth += 1
        elif text[pos] == '}':
            depth -= 1
            if depth == 0:
                inner = text[start:pos].strip()
                m = _LATEX_TEXT_RE.fullmatch(inner)
                return m.group(1).strip() if m else inner
    return text


def _zh_cue_polarity(cue, question=''):
    if cue in _ZH_BOTH:
        return 'both'
    q = question if isinstance(question, str) else ''
    asks_abnormal = any(w in q for w in _ZH_ABNORMAL)
    asks_normal = not asks_abnormal and any(w in q for w in _ZH_NORMAL)
    if cue.endswith('异常') and cue not in ('异常', '有异常', '存在异常'):
        return 'yes' if asks_normal else 'no'
    if cue in _ZH_NORMAL:
        return 'no' if asks_abnormal else 'yes'
    if cue in _ZH_ABNORMAL:
        return 'yes' if asks_abnormal else 'no'
    return 'yes' if cue in _ZH_YES else 'no'


def normalize_answer(answer, question='', yes_no=True):
    """Normalize English and Chinese SLAKE answers for deterministic matching."""
    if answer is None or pd.isna(answer):
        return ''
    if not isinstance(answer, bool) and hasattr(answer, 'is_integer') and answer.is_integer():
        answer = int(answer)
    text = _strip_thinking_and_boxed(str(answer)).lower()
    wrapped = _WRAPPED_PAREN_RE.fullmatch(text)
    if wrapped:
        text = wrapped.group(1) or wrapped.group(2)
    text = _INLINE_PAREN_RE.sub(' ', text).translate(_PUNCT_TABLE)
    text = ' '.join(w for w in text.split() if w not in _ARTICLES)
    if text == 'x ray':
        text = 'xray'
    if yes_no and _ZH_CUE_RE.fullmatch(text):
        pol = _zh_cue_polarity(text, question)
        if pol in ('yes', 'no'):
            return pol
    return text


def extract_yes_no(prediction, question=''):
    """Extract ``'yes'`` or ``'no'`` from a closed yes/no reply, or ``''`` if ambiguous.

    Strips ``<think>...</think>``, ``\\boxed{...}``, and ``*`` markdown emphasis first,
    then delegates English replies to :func:`YOrN_Extraction` (one of ``yes``/``no``
    present as a word, and not the other). A reply with both words or neither returns
    ``'Unknown'`` and maps to ``''`` (scored 0). Phrases like ``No one can tell``
    contain only ``no`` and resolve to ``'no'``, matching ``ImageYORNDataset`` across
    the rest of the toolkit. Chinese replies use the same single-polarity rule over
    Chinese yes/no cues, with ``正常``/``异常``/``健康`` polarity decided from ``question``.
    """
    if prediction is None or pd.isna(prediction):
        return ''
    text = _strip_thinking_and_boxed(str(prediction))
    if not text:
        return ''

    # process_punctuation's punctuation list ("; / [ ] \" { } ( ) = + \\ _ - > < @ ` , ? !")
    # omits "*", so strip "*" emphasis markers before delegating to YOrN_Extraction.
    yn = YOrN_Extraction(text.replace('*', ''))
    if yn != 'Unknown':
        return yn.lower()

    polarities = set()
    for cue in _ZH_CUE_RE.findall(text):
        pol = _zh_cue_polarity(cue, question)
        if pol == 'both':
            return ''
        polarities.add(pol)
    return next(iter(polarities)) if len(polarities) == 1 else ''


def score_sample(prediction, answer, answer_type, question=''):
    """Return ``(hit, recall, pred_norm, gt_norm)`` for a single SLAKE sample."""
    is_closed = str(answer_type).strip().lower() == 'closed'
    gt_norm = normalize_answer(answer, question, yes_no=is_closed)
    if is_closed and gt_norm in ('yes', 'no'):
        pred_norm = extract_yes_no(prediction, question)
        hit = float(pred_norm == gt_norm)
        return hit, hit, pred_norm, gt_norm

    pred_norm = normalize_answer(prediction, question, yes_no=is_closed)
    exact = float(pred_norm == gt_norm)
    if is_closed:
        return exact, exact, pred_norm, gt_norm
    gt_tokens = _TOKEN_RE.findall(gt_norm)
    if not gt_tokens:
        return exact, exact, pred_norm, gt_norm
    overlap = sum((Counter(gt_tokens) & Counter(_TOKEN_RE.findall(pred_norm))).values())
    return exact, overlap / len(gt_tokens), pred_norm, gt_norm


def _index_key(value):
    if not isinstance(value, bool) and hasattr(value, 'is_integer') and value.is_integer():
        return str(int(value))
    return str(value)


class SLAKE(ImageBaseDataset):
    """SLAKE bilingual (English/Chinese) radiology visual question answering benchmark."""

    TYPE = 'VQA'
    MODALITY = 'IMAGE'
    force_use_dataset_prompt = True
    PASS_K_HIT_COL = 'hit'
    REPO_ID = 'BoKelvin/SLAKE'
    REVISION = 'a9083ce6c34ac3ffb17671a605962924d8a8f9e9'
    SPLITS = {
        'SLAKE': ('test.json', None),
        'SLAKE_EN': ('test.json', 'en'),
        'SLAKE_ZH': ('test.json', 'zh'),
        'SLAKE_VAL': ('validation.json', None),
        'SLAKE_VAL_EN': ('validation.json', 'en'),
        'SLAKE_VAL_ZH': ('validation.json', 'zh'),
    }
    DATASET_URL = {name: '' for name in SPLITS}
    DATASET_MD5 = {name: None for name in SPLITS}

    @classmethod
    def supported_datasets(cls):
        return list(cls.SPLITS)

    def _download(self, filename):
        return hf_hub_download(self.REPO_ID, filename, repo_type='dataset', revision=self.REVISION)

    def _prepare_images(self, img_names):
        root = Path(self.img_root).resolve()
        missing = []
        for rel in sorted(set(img_names)):
            clean_rel = str(rel).lstrip('/')
            target = (root / clean_rel).resolve()
            if root not in target.parents:
                raise ValueError(f'SLAKE image path escapes cache directory: {rel!r}')
            if not target.is_file():
                missing.append((clean_rel, target))
        if not missing:
            return

        with zipfile.ZipFile(self._download('imgs.zip')) as zf:
            members = set(zf.namelist())
            for clean_rel, target in missing:
                member = f'imgs/{clean_rel}' if f'imgs/{clean_rel}' in members else clean_rel
                if member not in members:
                    raise FileNotFoundError(f'SLAKE image {clean_rel!r} not found in imgs.zip')
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_name(f'{target.stem}.{os.getpid()}.tmp')
                tmp.write_bytes(zf.read(member))
                tmp.replace(target)

    def load_data(self, dataset):
        self.img_root = osp.join(LMUDataRoot(), 'images', 'SLAKE')
        split_file, lang = self.SPLITS[dataset]
        with open(self._download(split_file), encoding='utf-8') as f:
            raw = json.load(f)

        rows = [{
            'index': int(item['qid']),
            'image_path': str(item['img_name']).lstrip('/'),
            'question': str(item['question']).strip(),
            'answer': str(item['answer']).strip(),
            'q_lang': str(item.get('q_lang', '')).strip().lower(),
            'category': str(item.get('answer_type', '')).strip().upper(),
            'modality': str(item.get('modality', '')).strip(),
            'location': str(item.get('location', '')).strip(),
            'content_type': str(item.get('content_type', '')).strip(),
        } for item in raw if lang is None or str(item.get('q_lang', '')).strip().lower() == lang]
        data = pd.DataFrame(rows)
        self._prepare_images(data['image_path'])
        return data

    def dump_image(self, line):
        return [osp.join(self.img_root, line['image_path'])]

    def build_prompt(self, line):
        if isinstance(line, numbers.Integral) and not isinstance(line, bool):
            line = self.data.iloc[int(line)]
        suffix = ZH_PROMPT_SUFFIX if str(line.get('q_lang', 'en')).strip().lower() == 'zh' else EN_PROMPT_SUFFIX
        return [
            dict(type='image', value=self.dump_image(line)[0]),
            dict(type='text', value=f"{line['question']}{suffix}")
        ]

    def _align_metadata(self, data):
        if not hasattr(self, 'data') or not isinstance(self.data, pd.DataFrame) or 'index' not in data:
            return data
        needed = [c for c in ('category', 'q_lang', 'modality', 'content_type', 'question', 'answer') if c not in data]
        if not needed:
            return data
        dedup = self.data.drop_duplicates('index')
        meta = dedup.set_index(pd.Index([_index_key(v) for v in dedup['index']]))
        aligned = data.copy()
        idx_keys = [_index_key(v) for v in aligned['index']]
        for col in needed:
            if col in meta.columns:
                aligned[col] = [meta.loc[k, col] if k in meta.index else '' for k in idx_keys]
        return aligned

    def evaluate(self, eval_file, **judge_kwargs):
        data = self._align_metadata(load(eval_file))
        for col in ('answer', 'prediction', 'category'):
            if col not in data:
                raise KeyError(f'Missing required column {col!r} in {eval_file}')

        questions = data['question'] if 'question' in data else [''] * len(data)
        scored = [
            score_sample(pred, ans, cat, q)
            for pred, ans, cat, q in zip(data['prediction'], data['answer'], data['category'], questions)
        ]
        cols = [list(col) for col in zip(*scored)] if scored else [[], [], [], []]
        data['hit'], data['recall'], data['pred_norm'], data['gt_norm'] = cols
        dump(data, get_intermediate_file_path(eval_file, '_results'))

        groups = [('Overall', data)]
        cat_lower = data['category'].astype(str).str.strip().str.lower()
        for label, key in (('Closed', 'closed'), ('Open', 'open')):
            sub = data[cat_lower == key]
            if len(sub):
                groups.append((label, sub))
        if 'q_lang' in data:
            langs = data['q_lang'].astype(str).str.strip().str.lower()
            for lang in ('en', 'zh'):
                sub = data[langs == lang]
                if len(sub):
                    groups.append((f'Language: {lang}', sub))
        for col, prefix in (('modality', 'Modality: '), ('content_type', 'Content: ')):
            if col in data:
                vals = data[col].astype(str).str.strip()
                for val in sorted(v for v in set(vals) if v):
                    groups.append((f'{prefix}{val}', data[vals == val]))

        result = pd.DataFrame([{
            'Category': name,
            'N': len(group),
            'Accuracy': float(group['hit'].mean() * 100.0) if len(group) else float('nan'),
            'Recall': float(group['recall'].mean() * 100.0) if len(group) else float('nan'),
        } for name, group in groups])
        dump(result, get_intermediate_file_path(eval_file, '_acc'))
        return result

    @classmethod
    def report_primary_metric(cls, metrics):
        if isinstance(metrics, pd.DataFrame):
            metrics = flatten_summary_metrics(metrics)
        key = 'Category=Overall|Accuracy'
        if isinstance(metrics, dict) and is_number(metrics.get(key)):
            return {key: float(metrics[key])}
        return super().report_primary_metric(metrics)
