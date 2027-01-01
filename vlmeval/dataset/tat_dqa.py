"""TAT-DQA: discrete reasoning over visually-rich financial documents (Zhu et al., ACM MM 2022).

Paper: https://arxiv.org/abs/2207.11871
Data:  https://huggingface.co/datasets/next-tat/TAT-DQA (CC-BY-4.0)

Loads annotations and renders original PDF pages at 144 DPI from the pinned Hugging Face release
into ``LMUData/images/TAT_DQA`` (the bundled release PNGs are 224x224 thumbnails). Scoring matches
the official Doc2SoarGraph evaluator (``tatqa_metric.py`` / ``tatqa_utils.py``, MIT) with
deterministic Exact Match, numeracy-focused F1, and scale accuracy (no LLM judge).
"""

import io
import json
import math
import numbers
import os
import os.path as osp
import re
import string
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load, toliststr
from vlmeval.smp.status_report import flatten_summary_metrics, is_number
from .image_base import ImageBaseDataset

SCALES = ('', 'thousand', 'million', 'billion', 'percent')
ANSWER_TYPES = ('span', 'multi-span', 'arithmetic', 'count')

PROMPT_PREFIX = ('Answer the question using the provided document pages.\n'
                 'Return a JSON object with keys "answer" and "scale".\n'
                 '"answer" must be a string, a number, or a list of strings for multiple spans.\n'
                 '"scale" must be one of "", "thousand", "million", "billion", or "percent".\n'
                 'For a numerical answer, give the value in the chosen scale '
                 '(for example, {"answer": 12.5, "scale": "percent"} for 12.5%).\n\n'
                 'Question: ')

_NUM_EXCLUDE = str.maketrans('', '', '\'"\\$€£¥%(),[]')
_PUNCT_TABLE = str.maketrans('', '', string.punctuation)
_ARTICLE_RE = re.compile(r'\b(a|an|the)\b', re.UNICODE)
_DOC_ID_RE = re.compile(r'^[0-9a-f]{32}$')
_THINK_CLOSE_RE = re.compile(r'</think>', re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r'<think\b', re.IGNORECASE)
_FENCE_RE = re.compile(r'```(?:json)?\s*\n?(.*?)```', re.IGNORECASE | re.DOTALL)
_LATEX_TEXT_RE = re.compile(r'\\(?:text|textbf|textrm|mathrm|mathbf)\s*\{(.*)\}', re.DOTALL)
_ANSWER_LINE_RE = re.compile(r'^(?:final\s+)?answer\s*[:：]\s*(.+?)\s*$', re.IGNORECASE)
_ANSWER_HEADER_RE = re.compile(r'^(?:final\s+)?answer\s*[:：]?\s*$', re.IGNORECASE)
_LEADING_PROSE_RE = re.compile(
    r'^\s*(?:the\s+(?:final\s+)?answer\s+is|(?:final\s+)?answer\s*[:：])\s*',
    re.IGNORECASE,
)
_BULLET_RE = re.compile(r'^\s*(?:[-*•]|\d+[.)])\s+(.+?)\s*$')
_NUM_WITH_SCALE_RE = re.compile(
    r'^\s*([+-]?(?:[$€£¥]\s*)?(?:\([\d,.\s]+\)|[\d,]+(?:\.\d+)?|\.\d+))'
    r'\s*(%|percent(?:ages?)?|thousands?|millions?|billions?)\s*\.?\s*$',
    re.IGNORECASE,
)
_NEG_PAREN_PCT_RE = re.compile(r'^\s*\(\s*([\d,]+(?:\.\d+)?|\.\d+)\s*%\s*\)\s*\.?\s*$')
_SCALE_ALIASES = {
    '': '',
    'none': '',
    'null': '',
    'n/a': '',
    'thousand': 'thousand',
    'thousands': 'thousand',
    'million': 'million',
    'millions': 'million',
    'billion': 'billion',
    'billions': 'billion',
    '%': 'percent',
    'pct': 'percent',
    'percent': 'percent',
    'percentage': 'percent',
    'percentages': 'percent',
}


def scale_to_num(scale):
    """Return the numeric multiplier associated with a TAT-DQA scale string."""
    low = str(scale).lower()
    if 'hundred' in low:
        return 100
    if 'thousand' in low:
        return 1000
    if 'million' in low:
        return 1000000
    if 'billion' in low:
        return 1000000000
    if 'percent' in low:
        return 0.01
    return 1


def _is_tat_number(text):
    words = ' '.join(w.translate(_NUM_EXCLUDE) for w in text.split()).split()
    if not words:
        return False
    try:
        num = float(words[0])
    except ValueError:
        return False
    if math.isnan(num):
        return False
    if len(words) >= 2 and scale_to_num(words[1]) == 1:
        return False
    return True


def _to_tat_number(text):
    cleaned = text.translate(_NUM_EXCLUDE)
    groups = re.findall(r'([+-]?\d+(\.\d+)?)|([+-]?\.\d+)', cleaned)
    if not groups or not groups[0][0]:
        return None
    raw = groups[0][0]
    val = float(raw) if '.' in raw else int(raw)
    word_scale = re.search(r'([\d.]+\s?[a-zA-Z]+)', text)
    scale_val = scale_to_num(word_scale.group(0)) if word_scale else 1
    neg_flag = -1 if re.search(r'(\([\d.\s%]+\))', text.strip()) else 1
    pct_flag = 0.01 if re.search(r'([\d.\s]+%)', text.strip()) else 1
    return round(val * scale_val * neg_flag * pct_flag, 4)


def normalize_tat_answer(text):
    """Normalize a string using the official TAT-QA / Doc2SoarGraph token pipeline."""
    parts = []
    for token in re.split(' ', text):
        tok = token.lower()
        if not _is_tat_number(tok):
            tok = tok.translate(_PUNCT_TABLE)
        if _is_tat_number(tok):
            tok = str(_to_tat_number(tok))
        tok = ' '.join(_ARTICLE_RE.sub(' ', tok).split())
        if tok.strip():
            parts.append(tok)
    return ' '.join(parts).strip()


def _format_answer_str(answers, scale):
    """Format sorted answer spans with scale into one normalized string."""
    parts = []
    for ans in sorted(answers, key=str):
        ans_str = str(ans)
        if _is_tat_number(ans_str):
            ans_num = _to_tat_number(ans_str)
            if ans_num is None:
                if scale:
                    ans_str = f'{ans_str} {scale}'
            elif '%' in ans_str:
                ans_str = f'{ans_num:.4f}'
            else:
                ans_str = f'{round(ans_num, 2) * scale_to_num(scale):.4f}'
        elif scale:
            ans_str = f'{ans_str} {scale}'
        parts.append(ans_str)
    return normalize_tat_answer(' '.join(parts))


def score_answer(gold, prediction, pred_scale):
    """Compute (em, f1, scale_em, pred_norm, gt_norm) matching Doc2SoarGraph TATEmAndF1."""
    gold_scale = '' if gold.get('scale') is None else str(gold['scale'])
    scale_em = float(pred_scale == gold_scale)

    answer_type = str(gold.get('answer_type', '')).strip().lower()
    raw_gold = gold['answer']
    if answer_type in ('span', 'multi-span'):
        if not isinstance(raw_gold, list):
            raise ValueError(f'TAT-DQA {answer_type!r} gold answer must be a list, got {type(raw_gold).__name__}')
        gold_answers = raw_gold
    elif answer_type == 'count':
        gold_answers = [str(int(raw_gold))]
    else:
        gold_answers = [str(raw_gold)]

    expected = _format_answer_str(gold_answers, gold_scale) if gold_answers else ''
    if prediction is None or prediction == '' or prediction == [] or not gold_answers:
        return 0.0, 0.0, scale_em, '', expected

    pred_list = prediction if isinstance(prediction, list) else [prediction]
    try:
        actual = _format_answer_str(pred_list, pred_scale or '')
    except (ValueError, TypeError, OverflowError):
        actual = ''

    exact = float(actual == expected)
    if answer_type in ('arithmetic', 'count'):
        return exact, exact, scale_em, actual, expected

    actual_tokens = set(actual.split())
    expected_tokens = set(expected.split())
    common = len(actual_tokens & expected_tokens)
    precision = common / float(len(actual_tokens)) if actual_tokens else 1.0
    recall = common / float(len(expected_tokens)) if expected_tokens else 1.0
    f1 = (2.0 * precision * recall) / (precision + recall) if (precision + recall) else 0.0
    return exact, float(round(np.float64(f1), 2)), scale_em, actual, expected


def _strip_thinking(text):
    parts = _THINK_CLOSE_RE.split(text)
    if len(parts) > 1:
        return parts[-1].strip()
    if _THINK_OPEN_RE.search(text):
        return _THINK_OPEN_RE.split(text)[0].strip()
    return text.strip()


def _extract_boxed(text):
    idx = text.rfind(r'\boxed{')
    if idx == -1:
        return None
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
                inner = m.group(1).strip() if m else inner
                return inner.replace(r'\%', '%').replace(r'\$', '$').replace(r'\{', '{').replace(r'\}', '}')
    return None


def _normalize_scale(raw):
    if raw is None:
        return ''
    if not isinstance(raw, str):
        return None
    return _SCALE_ALIASES.get(raw.strip().lower())


def _valid_scalar(value):
    if isinstance(value, bool):
        return False
    if isinstance(value, str):
        return True
    if isinstance(value, (int, float)):
        try:
            return math.isfinite(value)
        except OverflowError:
            return False
    return False


def _validate_json_payload(payload):
    """Validate a parsed JSON object against the TAT-DQA {answer, scale} schema."""
    if not isinstance(payload, dict) or 'answer' not in payload:
        return None
    if not set(payload).issubset({'answer', 'scale'}):
        return None
    scale = _normalize_scale(payload.get('scale', ''))
    if scale is None:
        return None
    ans = payload['answer']
    if isinstance(ans, list):
        if not ans or not all(_valid_scalar(x) for x in ans):
            return None
        return [str(x) for x in ans], scale
    if not _valid_scalar(ans) or (isinstance(ans, str) and not ans.strip()):
        return None
    return ans, scale


def _iter_balanced_braces(text):
    """Yield balanced {...} slices from right to left, respecting JSON string escapes."""
    starts = []
    spans = []
    in_str = False
    escaped = False
    for idx, ch in enumerate(text):
        if in_str:
            if escaped:
                escaped = False
            elif ch == '\\':
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == '{':
            starts.append(idx)
        elif ch == '}' and starts:
            spans.append((starts.pop(), idx + 1))
    for start, end in reversed(spans):
        yield text[start:end]


def _extract_json_reply(text):
    """Try to parse a JSON {answer, scale} object from raw, fenced, boxed, or prose text.

    Returns ``(answer, scale, found_json_like)``. If a JSON object with an ``"answer"`` key
    was found but failed schema validation, returns ``(None, None, True)`` so invalid JSON
    payloads do not leak into plain-text fallback scoring.
    """
    candidates = []
    fences = _FENCE_RE.findall(text)
    for block in reversed(fences):
        candidates.append(block.strip())
    boxed = _extract_boxed(text)
    if boxed is not None:
        candidates.append(boxed)
    stripped = text.strip()
    candidates.append(stripped)
    unwrapped = stripped.strip('*_` \t\n')
    if unwrapped != stripped:
        candidates.append(unwrapped)
    candidates.extend(_iter_balanced_braces(text))

    saw_invalid_schema = False
    seen = set()
    for cand in candidates:
        if not cand or cand in seen or not cand.startswith('{'):
            continue
        seen.add(cand)
        try:
            payload = json.loads(cand)
        except (ValueError, TypeError, OverflowError, RecursionError):
            continue
        if not isinstance(payload, dict):
            continue
        validated = _validate_json_payload(payload)
        if validated is not None:
            return validated[0], validated[1], True
        if 'answer' in payload:
            saw_invalid_schema = True
    return None, None, saw_invalid_schema


def _strip_markdown(text):
    s = text.strip()
    s = re.sub(r'^#+\s*', '', s)
    s = s.replace('**', '').replace('__', '').replace('`', '')
    # Strip symmetric italic *...* markers without disturbing multiplication or standalone *.
    s = re.sub(r'(?<!\w)\*([^*\n]+)\*(?!\w)', r'\1', s)
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        s = s[1:-1].strip()
    return s


def _split_numeric_scale(text):
    m_neg_pct = _NEG_PAREN_PCT_RE.fullmatch(text)
    if m_neg_pct:
        return f'({m_neg_pct.group(1)})', 'percent'
    m = _NUM_WITH_SCALE_RE.fullmatch(text)
    if m:
        num_part = m.group(1).strip()
        scale = _normalize_scale(m.group(2))
        if scale is not None:
            return num_part, scale
    if re.fullmatch(r'[+-]?(?:[$€£¥]\s*)?(?:\([\d,.\s]+\)|[\d,]+(?:\.\d+)?|\.\d+)\.', text):
        return text[:-1], ''
    return text, ''


def parse_prediction(prediction):
    """Parse a model reply into ``(answer, pred_scale, json_valid)``.

    Strips ``<think>...</think>`` blocks first, then parses JSON ``{"answer", "scale"}``
    (including fenced, boxed, bold-wrapped, or prose-embedded JSON). If no JSON answer is
    present, falls back to extracting a plain or markdown chat reply (with ``json_valid=False``).
    """
    if prediction is None or (isinstance(prediction, float) and math.isnan(prediction)):
        return None, None, False
    if isinstance(prediction, numbers.Real) and not isinstance(prediction, bool):
        val = float(prediction)
        if not math.isfinite(val):
            return None, None, False
        return (int(val) if val.is_integer() else val), '', False

    text = _strip_thinking(str(prediction))
    if not text:
        return None, None, False

    ans, scale, found_json = _extract_json_reply(text)
    if found_json:
        return ans, scale, (ans is not None)

    boxed = _extract_boxed(text)
    if boxed is not None:
        cleaned = _strip_markdown(boxed).replace('\u2212', '-')
        if not cleaned:
            return None, None, False
        val, inferred_scale = _split_numeric_scale(cleaned)
        return val, inferred_scale, False

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    extracted = None
    for idx, ln in enumerate(lines):
        plain_ln = _strip_markdown(ln)
        m = _ANSWER_LINE_RE.match(plain_ln)
        if m:
            extracted = m.group(1).strip()
        elif _ANSWER_HEADER_RE.match(plain_ln) and idx + 1 < len(lines):
            extracted = '\n'.join(lines[idx + 1:])

    candidate = extracted if extracted is not None else text
    cand_lines = [ln.strip() for ln in candidate.splitlines() if ln.strip()]
    if len(cand_lines) >= 2 and all(_BULLET_RE.match(ln) for ln in cand_lines):
        items = [_strip_markdown(_BULLET_RE.match(ln).group(1)).replace('\u2212', '-') for ln in cand_lines]
        items = [it for it in items if it]
        return (items, '', False) if items else (None, None, False)

    cleaned = _strip_markdown(candidate)
    cleaned = _LEADING_PROSE_RE.sub('', cleaned).strip()
    cleaned = _strip_markdown(cleaned).replace('\u2212', '-')
    if not cleaned:
        return None, None, False
    val, inferred_scale = _split_numeric_scale(cleaned)
    return val, inferred_scale, False


def _render_pdf_pages(pdf_bytes, dpi=144):
    """Render PDF bytes to ordered RGB PNG byte blobs at ``dpi``."""
    for mod_name in ('pymupdf', 'fitz'):
        try:
            mod = __import__(mod_name)
        except ImportError:
            continue
        with mod.open(stream=pdf_bytes, filetype='pdf') as doc:
            return [page.get_pixmap(dpi=dpi, alpha=False).tobytes('png') for page in doc]

    try:
        import pypdfium2 as pdfium
    except ImportError:
        pdfium = None
    if pdfium is not None:
        pdf = pdfium.PdfDocument(pdf_bytes)
        try:
            out = []
            for page in pdf:
                bitmap = page.render(scale=dpi / 72.0)
                buf = io.BytesIO()
                bitmap.to_pil().convert('RGB').save(buf, format='PNG')
                out.append(buf.getvalue())
            return out
        finally:
            pdf.close()

    try:
        from pdf2image import convert_from_bytes
    except ImportError:
        convert_from_bytes = None
    if convert_from_bytes is not None:
        out = []
        for img in convert_from_bytes(pdf_bytes, dpi=dpi):
            buf = io.BytesIO()
            img.convert('RGB').save(buf, format='PNG')
            out.append(buf.getvalue())
        return out

    raise ImportError('TAT-DQA requires pymupdf (fitz), pypdfium2, or pdf2image (with Poppler) '
                      'to render original PDF pages; the release PNGs are 224x224 thumbnails.')


def _decode_gold_answer(raw_answer, answer_type):
    if isinstance(raw_answer, list):
        return raw_answer
    if raw_answer is None or (isinstance(raw_answer, float) and math.isnan(raw_answer)):
        return [] if answer_type in ('span', 'multi-span') else ''
    if isinstance(raw_answer, str):
        try:
            parsed = json.loads(raw_answer)
        except (ValueError, TypeError):
            parsed = raw_answer
        else:
            if isinstance(parsed, (dict, bool)) or parsed is None:
                parsed = raw_answer
    else:
        parsed = raw_answer
    if answer_type in ('span', 'multi-span'):
        if isinstance(parsed, list):
            return [str(x) for x in parsed]
        return [str(parsed)]
    return parsed


def _clean_scale(raw_scale):
    if raw_scale is None or (isinstance(raw_scale, float) and math.isnan(raw_scale)) or pd.isna(raw_scale):
        return ''
    return str(raw_scale).strip().lower()


def _index_key(value):
    if isinstance(value, numbers.Real) and not isinstance(value, bool) and float(value).is_integer():
        return str(int(value))
    return str(value)


class TATDQA(ImageBaseDataset):
    """TAT-DQA visually-rich document QA benchmark with discrete numerical reasoning."""

    TYPE = 'VQA'
    MODALITY = 'IMAGE'
    force_use_dataset_prompt = True
    PASS_K_HIT_COL = 'em'

    HF_REPO = 'next-tat/TAT-DQA'
    HF_REVISION = 'bc46208b22f0bfe47152c98fd0938d238ce868c2'
    RENDER_DPI = 144
    SPLITS = {
        'TAT_DQA': ('test', 'tatdqa_dataset_test_gold.json', 'tatdqa_docs_test.zip'),
        'TAT_DQA_TEST': ('test', 'tatdqa_dataset_test_gold.json', 'tatdqa_docs_test.zip'),
        'TAT_DQA_DEV': ('dev', 'tatdqa_dataset_dev.json', 'tatdqa_docs_dev.zip'),
    }

    @classmethod
    def supported_datasets(cls):
        return list(cls.SPLITS)

    def _download(self, filename):
        return hf_hub_download(
            repo_id=self.HF_REPO,
            filename=filename,
            repo_type='dataset',
            revision=self.HF_REVISION,
        )

    def _prepare_doc_pages(self, archive, split_dir, doc_id):
        if not _DOC_ID_RE.fullmatch(doc_id):
            raise ValueError(f'Invalid TAT-DQA document ID: {doc_id!r}')
        meta_member = f'{split_dir}/{doc_id}.json'
        pdf_member = f'{split_dir}/{doc_id}.pdf'
        try:
            meta = json.loads(archive.read(meta_member))
        except (KeyError, json.JSONDecodeError) as err:
            raise ValueError(f'Missing or invalid document metadata {meta_member!r}') from err
        pages = meta.get('pages')
        if not isinstance(pages, list) or not pages:
            raise ValueError(f'Document metadata {meta_member!r} contains no pages')
        n_pages = len(pages)

        rel_paths = [f'{split_dir}/{doc_id}_{pg}.png' for pg in range(1, n_pages + 1)]
        root = Path(self.img_root)
        targets = [root / rel for rel in rel_paths]
        if all(t.is_file() and t.stat().st_size > 0 for t in targets):
            return rel_paths

        try:
            pdf_bytes = archive.read(pdf_member)
        except KeyError as err:
            raise FileNotFoundError(f'Missing PDF {pdf_member!r} in archive') from err

        rendered = _render_pdf_pages(pdf_bytes, dpi=self.RENDER_DPI)
        if len(rendered) != n_pages:
            raise ValueError(f'PDF {pdf_member!r} has {len(rendered)} pages, expected {n_pages}')
        for target, png_bytes in zip(targets, rendered):
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(f'{target.stem}.{os.getpid()}.tmp')
            tmp.write_bytes(png_bytes)
            tmp.replace(target)
        return rel_paths

    def load_data(self, dataset):
        self.img_root = osp.join(LMUDataRoot(), 'images', 'TAT_DQA')
        split_dir, json_file, zip_file = self.SPLITS[dataset]
        with open(self._download(json_file), encoding='utf-8') as f:
            records = json.load(f)

        rows = []
        seen_docs = set()
        seen_questions = set()
        with zipfile.ZipFile(self._download(zip_file)) as zf:
            for entry in records:
                doc_id = str(entry['doc']['uid']).strip()
                if doc_id in seen_docs:
                    raise ValueError(f'Duplicate TAT-DQA document ID: {doc_id!r}')
                seen_docs.add(doc_id)
                page_paths = self._prepare_doc_pages(zf, split_dir, doc_id)
                source = str(entry['doc'].get('source', '')).strip()
                for q in entry['questions']:
                    qid = str(q['uid']).strip()
                    if not qid or qid in seen_questions:
                        raise ValueError(f'Missing or duplicate TAT-DQA question ID: {qid!r}')
                    seen_questions.add(qid)
                    answer_type = str(q.get('answer_type', '')).strip().lower()
                    scale = str(q.get('scale', '')).strip().lower()
                    if answer_type not in ANSWER_TYPES or scale not in SCALES:
                        raise ValueError(f'Unsupported TAT-DQA answer_type={answer_type!r} or scale={scale!r}')
                    rows.append({
                        'index': len(rows),
                        'question_id': qid,
                        'doc_id': doc_id,
                        'image_path': page_paths,
                        'question': str(q['question']).strip(),
                        'answer': json.dumps(q['answer'], ensure_ascii=False, allow_nan=False),
                        'answer_type': answer_type,
                        'scale': scale,
                        'num_pages': len(page_paths),
                        'source': source,
                    })
        return pd.DataFrame(rows)

    def dump_image(self, line):
        paths = toliststr(line['image_path'])
        return [p if osp.isabs(p) else osp.join(self.img_root, p) for p in paths]

    def build_prompt(self, line):
        if isinstance(line, numbers.Integral) and not isinstance(line, bool):
            line = self.data.iloc[int(line)]
        msgs = [dict(type='image', value=p) for p in self.dump_image(line)]
        msgs.append(dict(type='text', value=f"{PROMPT_PREFIX}{line['question']}"))
        return msgs

    def _align_metadata(self, data):
        if not hasattr(self, 'data') or not isinstance(self.data, pd.DataFrame) or 'index' not in data:
            return data
        needed = [c for c in ('answer', 'answer_type', 'scale', 'num_pages', 'question', 'doc_id') if c not in data]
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
        for col in ('answer', 'answer_type', 'scale', 'prediction'):
            if col not in data:
                raise KeyError(f'Missing required column {col!r} in {eval_file}')

        ems, f1s, scale_ems, json_valids = [], [], [], []
        pred_answers, pred_scales, pred_norms, gt_norms = [], [], [], []
        for raw_pred, raw_ans, raw_type, raw_scale in zip(data['prediction'], data['answer'], data['answer_type'],
                                                          data['scale']):
            answer_type = str(raw_type).strip().lower()
            gold = {
                'answer': _decode_gold_answer(raw_ans, answer_type),
                'answer_type': answer_type,
                'scale': _clean_scale(raw_scale),
            }
            pred_ans, pred_scale, valid = parse_prediction(raw_pred)
            em, f1, scale_em, pred_norm, gt_norm = score_answer(gold, pred_ans, pred_scale)
            ems.append(em)
            f1s.append(f1)
            scale_ems.append(scale_em)
            json_valids.append(float(valid))
            pred_answers.append('' if pred_ans is None else json.dumps(pred_ans, ensure_ascii=False))
            pred_scales.append('' if pred_scale is None else pred_scale)
            pred_norms.append(pred_norm)
            gt_norms.append(gt_norm)

        data['em'] = ems
        data['f1'] = f1s
        data['scale_em'] = scale_ems
        data['json_valid'] = json_valids
        data['pred_answer'] = pred_answers
        data['pred_scale'] = pred_scales
        data['pred_norm'] = pred_norms
        data['gt_norm'] = gt_norms
        dump(data, get_intermediate_file_path(eval_file, '_results'))

        groups = [('Overall', data)]
        types = data['answer_type'].astype(str).str.strip().str.lower()
        for atype in ANSWER_TYPES:
            sub = data[types == atype]
            if len(sub):
                groups.append((f'Type: {atype}', sub))

        scales = pd.Series([_clean_scale(s) for s in data['scale']], index=data.index)
        for sc in SCALES:
            sub = data[scales == sc]
            if len(sub):
                label = 'none' if sc == '' else sc
                groups.append((f'Scale: {label}', sub))

        if 'num_pages' in data:
            pages = pd.to_numeric(data['num_pages'], errors='coerce')
            single = data[pages == 1]
            multi = data[pages > 1]
            if len(single):
                groups.append(('Pages: 1', single))
            if len(multi):
                groups.append(('Pages: 2+', multi))

        result = pd.DataFrame([{
            'Category': name,
            'N': len(group),
            'EM': float(group['em'].mean() * 100.0) if len(group) else float('nan'),
            'F1': float(group['f1'].mean() * 100.0) if len(group) else float('nan'),
            'Scale_Acc': float(group['scale_em'].mean() * 100.0) if len(group) else float('nan'),
            'JSON_Valid': float(group['json_valid'].mean() * 100.0) if len(group) else float('nan'),
        } for name, group in groups])
        dump(result, get_intermediate_file_path(eval_file, '_acc'))
        return result

    @classmethod
    def report_primary_metric(cls, metrics):
        if isinstance(metrics, pd.DataFrame):
            metrics = flatten_summary_metrics(metrics)
        key = 'Category=Overall|EM'
        if isinstance(metrics, dict) and is_number(metrics.get(key)):
            return {key: float(metrics[key])}
        return super().report_primary_metric(metrics)
