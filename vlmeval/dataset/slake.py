"""SLAKE: bilingual medical visual question answering (Liu et al., ISBI 2021).

Paper: https://arxiv.org/abs/2102.09542
Data:  https://huggingface.co/datasets/BoKelvin/SLAKE (CC-BY-4.0)

Loads annotations and images directly from the pinned official Hugging Face release into
``LMUData/images/SLAKE`` without requiring a separately hosted TSV. Supports English,
Chinese, and bilingual test and validation splits with deterministic scoring (no LLM judge):
- closed questions: normalized exact match, with yes/no extraction for verbose replies and
  question-polarity handling for Chinese abnormality questions
- open questions: normalized exact match and multiset token recall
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

EN_PROMPT_SUFFIX = '\nAnswer the question using a single word or phrase.'
ZH_PROMPT_SUFFIX = '\n请用一个词或短语回答问题。'

_ARTICLES = {'a', 'an', 'the'}
_EN_YES = {'yes', 'yeah', 'yep', 'true'}
_EN_NO = {'no', 'nope', 'false'}
_ZH_YES = {'是', '是的', '有', '包含', '可以', '能', '会', '存在', '健康', '正常'}
_ZH_NO = {
    '否',
    '不是',
    '没有',
    '无',
    '不包含',
    '不能',
    '不会',
    '不可以',
    '不存在',
    '不正常',
    '异常',
    '不健康',
    '无异常',
    '没有异常',
    '未见异常',
}
_ZH_ABNORMAL = ('不正常', '异常', '不健康')
_ZH_NORMAL = ('正常', '健康')
_ZH_NO_ABNORMAL = ('无异常', '没有异常', '未见异常')
_ZH_PUNCT = '！？｡。＂＃＄％＆＇（）＊＋，－／：；＜＝＞＠［＼］＾＿｀｛｜｝～、，。；：《》？【】（）'
_PUNCT_TABLE = str.maketrans({ch: ' ' for ch in string.punctuation + _ZH_PUNCT})

_THINK_CLOSE_RE = re.compile(r'</think>', re.IGNORECASE)
_WRAPPED_PAREN_RE = re.compile(r'(?:\(([^()（）]+)\)|（([^()（）]+)）)[.。]?')
_TOKEN_RE = re.compile(r'[a-z0-9]+|[\u4e00-\u9fff]')
_CONTRADICTION_RE = re.compile(
    r'\b(?:yes\s*(?:and|or|/)\s*no|no\s*(?:and|or|/)\s*yes)\b|是或否|正常或不正常|正常或异常',
    re.IGNORECASE,
)
_HEDGE_RE = re.compile(r'\b(?:not\s+sure|unsure|uncertain|cannot|can\'t)\b|不确定', re.IGNORECASE)
_EN_DECL_RE = re.compile(
    r'(?:the\s+)?(?:final\s+)?answer[*_`"\']*\s*(?:is\b\s*:?|:)\s*[*_`"\'“”(\[]*'
    r'(yes|no)(?:$|[\r\n,.;:!)）\]"\'*`”’\-—–])',
    re.IGNORECASE,
)
_ZH_DECL_RE = re.compile(r'答案[*_`"\']*\s*(?:是|为|：|:)\s*[*_`"\'“”(\[]*'
                         r'(没有异常|未见异常|是的|不是|不包含|包含|不可以|可以|不存在|存在|不正常|无异常|不健康|正常|异常|健康|没有|有|是|否)')
_EN_OPEN_YESNO_RE = re.compile(r'^(yes|no)(?:$|[\r\n,.;:!)）\]"\'*`”’\-—–])', re.IGNORECASE)
_EN_NUM_ABBREV_RE = re.compile(r'^no\.\s*\d', re.IGNORECASE)
_ZH_MULTI_PREFIXES = (
    '没有异常',
    '未见异常',
    '不包含',
    '不可以',
    '不存在',
    '不正常',
    '无异常',
    '不健康',
    '是的',
    '不是',
    '没有',
    '包含',
    '可以',
    '存在',
    '正常',
    '异常',
    '健康',
)
_ZH_SINGLE_PREFIX_RE = re.compile(r'^(是|否|有|无|能|会)(?:$|[\s,.;:!?，。；：！？、）)])')


def _strip_thinking(text):
    parts = _THINK_CLOSE_RE.split(text)
    if len(parts) > 1:
        return parts[-1].strip()
    return text


def _extract_boxed(text):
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
                after = text[pos + 1:]
                if _EN_DECL_RE.search(after) or _ZH_DECL_RE.search(after):
                    return text
                inner = text[start:pos].strip()
                m = re.fullmatch(r'\\(?:text|textbf|textrm|mathrm|mathbf)\s*\{(.*)\}', inner, re.DOTALL)
                return m.group(1).strip() if m else inner
    return text


def _normalize_yes_no(text, question=''):
    asks_abnormal = any(word in question for word in _ZH_ABNORMAL)
    asks_normal = not asks_abnormal and any(word in question for word in _ZH_NORMAL)
    if asks_abnormal:
        if text in _ZH_NORMAL or text in _ZH_NO_ABNORMAL:
            return 'no'
        if text in _ZH_ABNORMAL:
            return 'yes'
    elif asks_normal:
        if text in _ZH_NO_ABNORMAL:
            return 'yes'
    if text in _EN_YES or text in _ZH_YES:
        return 'yes'
    if text in _EN_NO or text in _ZH_NO:
        return 'no'
    return text


def normalize_answer(answer, question='', yes_no=True):
    """Normalize English and Chinese SLAKE answers for deterministic matching."""
    if answer is None or pd.isna(answer):
        return ''
    if not isinstance(answer, bool) and hasattr(answer, 'is_integer') and answer.is_integer():
        answer = int(answer)
    text = _extract_boxed(_strip_thinking(str(answer))).strip().lower()
    wrapped = _WRAPPED_PAREN_RE.fullmatch(text)
    if wrapped:
        text = wrapped.group(1) or wrapped.group(2)
    text = re.sub(r'\([^)]*\)', ' ', text)
    text = re.sub(r'（[^）]*）', ' ', text)
    text = text.translate(_PUNCT_TABLE)
    words = [w for w in text.split() if w not in _ARTICLES]
    text = ' '.join(words)
    if text == 'x ray':
        text = 'xray'
    return _normalize_yes_no(text, question) if yes_no else text


def extract_yes_no(prediction, question=''):
    """Extract an unambiguous yes/no answer from a short or verbose reply."""
    norm = normalize_answer(prediction, question, yes_no=True)
    if norm in ('yes', 'no'):
        return norm
    if prediction is None or pd.isna(prediction):
        return ''
    text = _extract_boxed(_strip_thinking(str(prediction))).strip()
    if not text or _CONTRADICTION_RE.search(text):
        return ''

    en_matches = list(_EN_DECL_RE.finditer(text))
    if en_matches:
        match = en_matches[-1]
        if _EN_NUM_ABBREV_RE.match(text[match.start(1):]):
            return ''
        prefix = re.split(r'[.!?\n]', text[:match.start()])[-1]
        return '' if _HEDGE_RE.search(prefix) else match.group(1).lower()

    zh_matches = list(_ZH_DECL_RE.finditer(text))
    if zh_matches:
        match = zh_matches[-1]
        prefix = re.split(r'[。！？.!?\n]', text[:match.start()])[-1]
        return '' if _HEDGE_RE.search(prefix) else _normalize_yes_no(match.group(1), question)

    stripped = text.lstrip(' \t\n\r*_`"\'“‘')
    if _EN_NUM_ABBREV_RE.match(stripped):
        return ''
    en_open = _EN_OPEN_YESNO_RE.match(stripped)
    if en_open:
        return en_open.group(1).lower()

    for token in _ZH_MULTI_PREFIXES:
        if stripped.startswith(token):
            return _normalize_yes_no(token, question)
    zh_open = _ZH_SINGLE_PREFIX_RE.match(stripped)
    if zh_open:
        return _normalize_yes_no(zh_open.group(1), question)
    return ''


def _tokenize(text):
    return _TOKEN_RE.findall(text)


def score_sample(prediction, answer, answer_type, question=''):
    """Return ``(hit, recall, pred_norm, gt_norm)`` for a single SLAKE sample."""
    is_closed = str(answer_type).strip().lower() == 'closed'
    pred_norm = normalize_answer(prediction, question, yes_no=is_closed)
    gt_norm = normalize_answer(answer, question, yes_no=is_closed)
    if is_closed:
        if gt_norm in ('yes', 'no'):
            extracted = extract_yes_no(prediction, question)
            if extracted:
                pred_norm = extracted
        hit = float(pred_norm == gt_norm)
        return hit, hit, pred_norm, gt_norm

    exact = float(pred_norm == gt_norm)
    gt_tokens = _tokenize(gt_norm)
    if not gt_tokens:
        return exact, exact, pred_norm, gt_norm
    overlap = sum((Counter(gt_tokens) & Counter(_tokenize(pred_norm))).values())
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

        zip_path = self._download('imgs.zip')
        with zipfile.ZipFile(zip_path) as zf:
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

        rows = []
        for item in raw:
            q_lang = str(item.get('q_lang', '')).strip().lower()
            if lang is not None and q_lang != lang:
                continue
            rows.append({
                'index': int(item['qid']),
                'image_path': str(item['img_name']).lstrip('/'),
                'question': str(item['question']).strip(),
                'answer': str(item['answer']).strip(),
                'q_lang': q_lang,
                'category': str(item.get('answer_type', '')).strip().upper(),
                'modality': str(item.get('modality', '')).strip(),
                'location': str(item.get('location', '')).strip(),
                'content_type': str(item.get('content_type', '')).strip(),
            })
        data = pd.DataFrame(rows)
        self._prepare_images(data['image_path'])
        return data

    def dump_image(self, line):
        return [osp.join(self.img_root, line['image_path'])]

    def build_prompt(self, line):
        if isinstance(line, numbers.Integral) and not isinstance(line, bool):
            line = self.data.iloc[int(line)]
        img_path = self.dump_image(line)[0]
        lang = str(line.get('q_lang', 'en')).strip().lower()
        suffix = ZH_PROMPT_SUFFIX if lang == 'zh' else EN_PROMPT_SUFFIX
        return [dict(type='image', value=img_path), dict(type='text', value=f"{line['question']}{suffix}")]

    def _align_metadata(self, data):
        if not hasattr(self, 'data') or not isinstance(self.data, pd.DataFrame):
            return data
        needed = [c for c in ('category', 'q_lang', 'modality', 'content_type', 'question', 'answer') if c not in data]
        if not needed or 'index' not in data:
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
        data['hit'] = [x[0] for x in scored]
        data['recall'] = [x[1] for x in scored]
        data['pred_norm'] = [x[2] for x in scored]
        data['gt_norm'] = [x[3] for x in scored]
        dump(data, get_intermediate_file_path(eval_file, '_results'))

        cat_lower = data['category'].astype(str).str.strip().str.lower()
        groups = [('Overall', data)]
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
        if 'modality' in data:
            mods = data['modality'].astype(str).str.strip()
            for mod in sorted(m for m in set(mods) if m):
                groups.append((f'Modality: {mod}', data[mods == mod]))
        if 'content_type' in data:
            ctypes = data['content_type'].astype(str).str.strip()
            for ctype in sorted(c for c in set(ctypes) if c):
                groups.append((f'Content: {ctype}', data[ctypes == ctype]))

        rows = [{
            'Category': name,
            'N': len(group),
            'Accuracy': float(group['hit'].mean() * 100.0) if len(group) else float('nan'),
            'Recall': float(group['recall'].mean() * 100.0) if len(group) else float('nan'),
        } for name, group in groups]
        result = pd.DataFrame(rows)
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
