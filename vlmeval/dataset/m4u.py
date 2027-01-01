"""M4U: multi-discipline multilingual STEM and healthcare MCQ benchmark.

Paper: Wang et al., "M4U: Evaluating Multilingual Understanding and Reasoning for Large
       Multimodal Models" (WACV 2026; https://arxiv.org/abs/2405.15638)
Data:  https://huggingface.co/datasets/M4U-Benchmark/M4U
       https://huggingface.co/datasets/M4U-Benchmark/M4U-mini
       (HF dataset cards and GitHub repo M4U-Benchmark/M4U declare MIT; arXiv:2405.15638v2
       Section VIII-A states CC BY-NC-SA. Both permit public redistribution.)

Loads Parquet splits directly from the pinned official Hugging Face releases, caches unique
images under ``LMUData/images/M4U``, preserves interleaved ``<image_k>`` placement in
questions and options, and scores deterministically without an LLM judge.
"""

import hashlib
import json
import numbers
import os
import os.path as osp
import re
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load
from vlmeval.smp.status_report import flatten_summary_metrics, is_number
from .image_base import ImageBaseDataset

# Official prompt instructions from M4U-Benchmark/M4U/utils.py (en, de, zh) plus direct
# translations of the English instruction for the three M4U-mini languages (ja, ar, th).
PROMPT_INSTRUCTIONS = {
    'en': "Answer with the option's letter from the given choices directly.",
    'de': 'Antworten Sie direkt mit dem Buchstaben der gegebenen Optionen.',
    'zh': '直接用给定选项的字母回答.',
    'ja': '与えられた選択肢の中から正解のアルファベットを直接答えてください。',
    'ar': 'أجب مباشرة بحرف الخيار الصحيح من الخيارات المعطاة.',
    'th': 'ตอบด้วยตัวอักษรของตัวเลือกที่ถูกต้องจากตัวเลือกที่กำหนดโดยตรง',
}

_FIELDS = ('science', 'engineering', 'healthcare')
_MAIN_LANGS = ('en', 'zh', 'de')
_MINI_LANGS = ('en', 'zh', 'de', 'ja', 'ar', 'th')

_FULLWIDTH_TRANS = str.maketrans(
    'ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ',
    'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz',
)
_IMAGE_TAG_RE = re.compile(r'<image_(\d+)>')
_THINK_CLOSE_RE = re.compile(r'</think>', re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r'<think\b', re.IGNORECASE)
_LATEX_WRAP_RE = re.compile(
    r'\\(?:text|textbf|textrm|mathrm|mathbf|boldsymbol|mathit)\s*\{(.*)\}',
    re.DOTALL,
)
_MD_UNDERSCORE_RE = re.compile(r'(?<!\w)__+|__+(?!\w)')
_LINE_PREFIX_RE = re.compile(r'^(?:[#>\-•\s]+)+')
_OUTER_QUOTES = '"\'「」【】《》'

_BARE_CHOICE_RE = re.compile(r'^[\(\[（【]?\s*([A-Za-z])\s*[\)\]）】]?[\.。!\):：]?$')
_BOXED_CHOICE_RE = re.compile(
    r'^(?:(?:option|choice|answer|答案|选项|antwort|答え|正解|الإجابة|คำตอบ)\s*[:：=]?\s*)?'
    r'[\(\[（【]?\s*([A-Za-z])\s*[\)\]）】]?[\.。!\):：]?$',
    re.IGNORECASE,
)
_LEADING_CHOICE_RE = re.compile(r'^[\(\[（【]?([A-Z])[\)\]）】]?[\.\):：]\s+(.+)$')

_AMBIGUOUS_FOLLOW_RE = re.compile(
    r'^\s*(?:or|and|/|、|或|或者|以及|oder|und|または|および|أو|و|หรือ|และ)\s*'
    r'[\(\[（【]?([A-Za-z])[\)\]）】]?(?![A-Za-z0-9])',
    re.IGNORECASE,
)

# Explicit answer declarations across all six M4U languages.
_EXPLICIT_PATTERNS = [
    re.compile(
        r'(?:(?:the\s+)?(?:final\s+|correct\s+|best\s+)?["\']?(?:answer|option|choice)["\']?\s*'
        r'(?:is|should\s+be|would\s+be|[:：=])'
        r'|(?:choose|select|pick))\s*'
        r'(?:option\s+|choice\s+)?'
        r'["\'\(\[（【]?(?!(?-i:a)\s+[A-Za-z0-9])([A-Za-z])["\'\)\]）】]?(?![A-Za-z0-9])',
        re.IGNORECASE,
    ),
    re.compile(
        r'(?:option|choice)\s+[\(\[（【]?([A-Za-z])[\)\]）】]?\s+is\s+(?:the\s+)?(?:correct|right|best)\b',
        re.IGNORECASE,
    ),
    re.compile(r'(?<![A-Za-z0-9_])[\(\[（【]?([A-Z])[\)\]）】]?\s+(?i:is\s+(?:the\s+)?(?:correct|right|best)\b)', ),
    re.compile(
        r'(?i:(?:therefore|thus|hence|so),?\s+(?:option\s+|choice\s+)?)'
        r'[\(\[（【]?([A-Z])[\)\]）】]?(?:\s*[\.!。])?\s*$', ),
    re.compile(
        r'(?:→|⇒|->)\s*(?:option\s+|choice\s+)?[\(\[（【]?([A-Z])[\)\]）】]?(?![A-Za-z0-9])',
        re.IGNORECASE,
    ),
    re.compile(
        r'(?:(?:最终|正确)?(?:答案|选项|选择)\s*(?:是|为|应为|应该是|[:：=])'
        r'|(?:故选|应选|(?<![不要没非别])选择|(?<![不要没非别])选))\s*'
        r'[\(\[（【]?([A-Za-z])[\)\]）】]?(?![A-Za-z0-9])', ),
    re.compile(
        r'(?:die\s+)?(?:richtige\s+|korrekte\s+|endgültige\s+)?(?:Antwort|Option|Wahl)\s*'
        r'(?:ist|lautet|[:：=])\s*(?:Option\s+)?[\(\[]?([A-Za-z])[\)\]]?(?![A-Za-z0-9])',
        re.IGNORECASE,
    ),
    re.compile(r'(?:最終的な|正しい)?(?:答え|正解|回答|選択肢)\s*(?:は|[:：=])\s*'
               r'[\(\[（【]?([A-Za-z])[\)\]）】]?(?![A-Za-z0-9])', ),
    re.compile(r'(?:選択肢\s*)?[\(\[（【]?([A-Z])[\)\]）】]?\s*(?:が正解|が正しい)', ),
    re.compile(
        r'(?:الإجابة|الجواب|الخيار)(?:\s+(?:الصحيحة|الصحيح|النهائية))?\s*'
        r'(?:(?:هي|هو)\s*[:：=]?|[:：=])\s*[\(\[]?([A-Za-z])[\)\]]?(?![A-Za-z0-9])', ),
    re.compile(
        r'(?:คำตอบ(?:ที่ถูกต้อง)?|ตัวเลือก(?:ที่ถูกต้อง)?|ตอบ)\s*'
        r'(?:คือ\s*[:：=]?|[:：=])?\s*[\(\[]?([A-Za-z])[\)\]]?(?![A-Za-z0-9])', ),
]

_REFUSAL_RE = re.compile(
    r"(?:cannot|can't|unable\s+to|impossible\s+to)\s+(?:determine|tell|answer|identify|decide)"
    r'|not\s+enough\s+information'
    r'|无法确定|无法判断|不能确定|不确定'
    r'|kann\s+nicht\s+bestimmt|nicht\s+eindeutig',
    re.IGNORECASE,
)

_BRACKETED_CHOICE_RE = re.compile(r'(?<![A-Za-z0-9_])[\(\[（【]([A-Z])[\)\]）】](?![A-Za-z0-9_])')
_STANDALONE_CHOICE_RE = re.compile(r'(?<![A-Za-z0-9_+\-*/=^\\])([A-Z])(?![A-Za-z0-9_+\-*/=^\\])')
_NEGATED_PREFIX_RE = re.compile(
    r'(?:\b(?:not|no|neither|except|excluding|unlike|nor)|不是|并非|不要?选|别选|没选|排除|非|'
    r'nicht|ไม่ใช่|ليس)\s*$',
    re.IGNORECASE,
)
_NEGATED_SUFFIX_RE = re.compile(
    r'^\s*(?:is\s+(?:not|wrong|incorrect|false|invalid|ruled\s+out)|'
    r'不对|不正确|错误|错|有误|ist\s+(?:falsch|nicht\s+richtig)|'
    r'ではなく|ではない|は誤り|は間違い)',
    re.IGNORECASE,
)
_CONTEXT_NOUN_RE = re.compile(
    r'(?:\d|\b(?:vitamin|type|group|class|grade|stage|panel|figure|fig\.?|point|line|plane|'
    r'angle|node|vertex|axis|hepatitis|level|phase|region|segment|part|subpanel|spectrum|'
    r'blood\s+type))\s*$',
    re.IGNORECASE,
)
_PAIR_AMBIGUITY_RE = re.compile(
    r'(?<![A-Za-z0-9_])[\(\[（【]?([A-Z])[\)\]）】]?\s*'
    r'(?:or|and|/|、|或|或者|oder|または|أو|หรือ)\s*'
    r'[\(\[（【]?([A-Z])[\)\]）】]?(?![A-Za-z0-9_])',
    re.IGNORECASE,
)


def _image_ext(raw_bytes):
    if raw_bytes.startswith(b'\x89PNG\r\n\x1a\n'):
        return '.png'
    if raw_bytes.startswith(b'RIFF') and raw_bytes[8:12] == b'WEBP':
        return '.webp'
    if raw_bytes.startswith((b'GIF87a', b'GIF89a')):
        return '.gif'
    return '.jpg'


def _strip_thinking(text):
    if _THINK_CLOSE_RE.search(text):
        return _THINK_CLOSE_RE.split(text)[-1].strip()
    if _THINK_OPEN_RE.search(text):
        return ''
    return text.strip()


def _extract_last_boxed(text):
    """Return the inner string of the last balanced ``\\boxed{...}`` span, or ``None``."""
    last_inner = None
    pos = 0
    marker = r'\boxed{'
    while True:
        idx = text.find(marker, pos)
        if idx == -1:
            break
        start = idx + len(marker)
        depth = 1
        end = -1
        for cur in range(start, len(text)):
            if text[cur] == '{':
                depth += 1
            elif text[cur] == '}':
                depth -= 1
                if depth == 0:
                    end = cur
                    break
        if end == -1:
            break
        last_inner = text[start:end].strip()
        pos = end + 1
    if last_inner is None:
        return None
    while True:
        m = _LATEX_WRAP_RE.fullmatch(last_inner)
        if not m:
            break
        last_inner = m.group(1).strip()
    return last_inner


def _clean_markdown(text):
    text = text.replace('*', '').replace('`', '').replace('$', '')
    return _MD_UNDERSCORE_RE.sub('', text)


def _normalize_option_text(text):
    cleaned = _IMAGE_TAG_RE.sub(' ', str(text))
    cleaned = _clean_markdown(cleaned.translate(_FULLWIDTH_TRANS))
    cleaned = ' '.join(cleaned.lower().split())
    return cleaned.strip(' .。!?,;:"\'()（）[]【】')


def _match_option_text(text, options, allow_substring=True):
    """Match normalized text against non-image option strings (exact first, then unique boundary)."""
    norm_text = _normalize_option_text(text)
    if not norm_text:
        return ''
    text_opts = {}
    for i, opt in enumerate(options):
        opt_norm = _normalize_option_text(opt)
        if opt_norm:
            text_opts[chr(65 + i)] = opt_norm
    if not text_opts:
        return ''

    exact = [letter for letter, opt_norm in text_opts.items() if norm_text == opt_norm]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1 or not allow_substring:
        return ''

    if len(norm_text) > 2 * sum(len(v) for v in text_opts.values()) + 40:
        return ''

    hits = []
    for letter, opt_norm in text_opts.items():
        if len(opt_norm) < 2:
            continue
        left = r'(?<![a-z0-9.])' if opt_norm[0].isalnum() else ''
        right = r'(?![a-z0-9.])' if opt_norm[-1].isalnum() else ''
        if re.search(left + re.escape(opt_norm) + right, norm_text):
            hits.append(letter)
    return hits[0] if len(hits) == 1 else ''


def _match_explicit(text, valid_set):
    """Return the last unambiguous explicit choice declaration in ``text``, or ``''``."""
    best_end = -1
    best_letter = ''
    best_ambiguous = False
    for pattern in _EXPLICIT_PATTERNS:
        for match in pattern.finditer(text):
            letter = match.group(1).upper()
            if letter not in valid_set:
                continue
            amb = _AMBIGUOUS_FOLLOW_RE.match(text[match.end():])
            is_ambiguous = bool(amb and amb.group(1).upper() in valid_set and amb.group(1).upper() != letter)
            if match.end() > best_end:
                best_end = match.end()
                best_letter = letter
                best_ambiguous = is_ambiguous
    return '' if best_ambiguous else best_letter


def _is_ambiguous_pair(text, valid_set):
    for m in _PAIR_AMBIGUITY_RE.finditer(text):
        a, b = m.group(1).upper(), m.group(2).upper()
        if a in valid_set and b in valid_set and a != b:
            return True
    return False


def extract_choice(prediction, options):
    """Deterministically extract a valid choice letter (``A``..``F``) or ``''`` if unresolved.

    Strips ``<think>...</think>``, resolves balanced ``\\boxed{...}`` when it names a valid
    choice or option, strips markdown formatting without splitting words, checks the final
    non-empty line and multilingual explicit answer phrases (EN/ZH/DE/JA/AR/TH), then falls
    back to unambiguous letter extraction and unique non-image option-text matching. Returns
    ``''`` (never guesses) on empty, refused, out-of-range, or ambiguous replies.
    """
    if prediction is None or pd.isna(prediction):
        return ''
    raw = str(prediction).translate(_FULLWIDTH_TRANS).strip()
    if not raw or 'Failed to obtain answer via API' in raw:
        return ''

    valid_choices = [chr(65 + i) for i in range(len(options))]
    valid_set = set(valid_choices)
    if not valid_set:
        return ''

    text = _strip_thinking(raw)
    if not text:
        return ''

    # 1. Check the last balanced \boxed{...} span when it directly specifies a valid choice.
    boxed = _extract_last_boxed(text)
    if boxed is not None:
        boxed_clean = _clean_markdown(boxed).strip().strip(_OUTER_QUOTES).strip()
        if _is_ambiguous_pair(boxed_clean, valid_set):
            return ''
        m = _BOXED_CHOICE_RE.fullmatch(boxed_clean)
        if m and m.group(1).upper() in valid_set:
            return m.group(1).upper()
        exp_boxed = _match_explicit(boxed_clean, valid_set)
        if exp_boxed:
            return exp_boxed
        m_lead = _LEADING_CHOICE_RE.fullmatch(boxed_clean)
        if m_lead and m_lead.group(1) in valid_set:
            return m_lead.group(1)
        boxed_text_match = _match_option_text(boxed_clean, options, allow_substring=False)
        if boxed_text_match:
            return boxed_text_match

    clean = _clean_markdown(text).strip()
    if not clean:
        return ''

    # 2. Check the final non-empty line for a standalone choice, explicit declaration, or
    #    single-choice "B. <option text>" line.
    lines = [line.strip() for line in clean.splitlines() if line.strip()]
    if lines:
        last_line = _LINE_PREFIX_RE.sub('', lines[-1]).strip().strip(_OUTER_QUOTES).strip()
        m_bare = _BARE_CHOICE_RE.fullmatch(last_line)
        if m_bare and m_bare.group(1).upper() in valid_set:
            return m_bare.group(1).upper()
        exp_last = _match_explicit(last_line, valid_set)
        if exp_last:
            return exp_last
        m_lead = _LEADING_CHOICE_RE.fullmatch(last_line)
        if m_lead and m_lead.group(1) in valid_set:
            letter, rest = m_lead.group(1), m_lead.group(2)
            if not _is_ambiguous_pair(last_line, valid_set):
                opt_match = _match_option_text(rest, options, allow_substring=False)
                if opt_match == letter or (len(lines) == 1 and not _REFUSAL_RE.search(clean)):
                    return letter

    # 3. Check explicit multilingual answer declarations anywhere in the post-think reply.
    exp_any = _match_explicit(clean, valid_set)
    if exp_any:
        return exp_any

    # 4. Reject refusals and explicit "A or B" ambiguity before falling back to bare letters.
    if _REFUSAL_RE.search(clean) or _is_ambiguous_pair(clean, valid_set):
        return ''

    # 5. Leading option prefix on a single-option reply (e.g. "B. Because ...").
    first_line = _LINE_PREFIX_RE.sub('', lines[0]).strip().strip(_OUTER_QUOTES).strip() if lines else ''
    m_first = _LEADING_CHOICE_RE.fullmatch(first_line)
    if m_first and m_first.group(1) in valid_set:
        prefixed_lines = {
            m.group(1)
            for ln in lines
            if (m := _LEADING_CHOICE_RE.fullmatch(_LINE_PREFIX_RE.sub('', ln).strip())) and m.group(1) in valid_set
        }
        if prefixed_lines == {m_first.group(1)}:
            return m_first.group(1)

    # 6. Unique bracketed choice such as "(B)" or "（C）" (skipping negated mentions).
    bracketed = set()
    for m in _BRACKETED_CHOICE_RE.finditer(clean):
        letter = m.group(1)
        if (letter in valid_set and not _NEGATED_PREFIX_RE.search(clean[:m.start()])
                and not _NEGATED_SUFFIX_RE.search(clean[m.end():])):
            bracketed.add(letter)
    if len(bracketed) == 1:
        return next(iter(bracketed))

    # 7. Unique standalone uppercase choice letter, guarded against the English article "A",
    #    negations, and scientific symbols/units (e.g. "37 C", "vitamin D", "Point A").
    standalone = set()
    for m in _STANDALONE_CHOICE_RE.finditer(clean):
        letter = m.group(1)
        if letter not in valid_set:
            continue
        prefix = clean[:m.start()]
        suffix = clean[m.end():]
        if letter == 'A' and re.match(r'\s+[a-z]', suffix):
            continue
        if (_NEGATED_PREFIX_RE.search(prefix) or _CONTEXT_NOUN_RE.search(prefix) or _NEGATED_SUFFIX_RE.search(suffix)):
            continue
        standalone.add(letter)
    if len(standalone) == 1:
        return next(iter(standalone))

    # 8. Unique non-image option-text fallback.
    return _match_option_text(clean, options, allow_substring=True)


def score_sample(prediction, answer, options):
    """Return ``(hit, parsed, gt)`` for a single M4U multiple-choice sample."""
    gt = str(answer).strip().upper() if answer is not None and not pd.isna(answer) else ''
    parsed = extract_choice(prediction, options)
    return float(bool(gt) and parsed == gt), parsed, gt


def _parse_options(raw_options):
    if isinstance(raw_options, str):
        return list(json.loads(raw_options))
    return list(raw_options)


def _index_key(value):
    if not isinstance(value, bool) and hasattr(value, 'is_integer') and value.is_integer():
        return str(int(value))
    return str(value)


class M4U(ImageBaseDataset):
    """M4U multilingual multi-discipline STEM and healthcare MCQ benchmark."""

    TYPE = 'MCQ'
    MODALITY = 'IMAGE'
    DEFAULT_JUDGE_MODEL = 'exact_matching'
    force_use_dataset_prompt = True
    PASS_K_HIT_COL = 'hit'

    REPO_ID = 'M4U-Benchmark/M4U'
    REVISION = '52742ca861efb853af5b23793a4ffaba22111514'
    MINI_REPO_ID = 'M4U-Benchmark/M4U-mini'
    MINI_REVISION = '4ca27dec5effdb8339a354759708a14deeee946f'

    SPLITS = {
        'M4U': (REPO_ID, REVISION, _FIELDS, _MAIN_LANGS),
        'M4U_EN': (REPO_ID, REVISION, _FIELDS, ('en', )),
        'M4U_ZH': (REPO_ID, REVISION, _FIELDS, ('zh', )),
        'M4U_DE': (REPO_ID, REVISION, _FIELDS, ('de', )),
        'M4U_Science': (REPO_ID, REVISION, ('science', ), _MAIN_LANGS),
        'M4U_Engineering': (REPO_ID, REVISION, ('engineering', ), _MAIN_LANGS),
        'M4U_Healthcare': (REPO_ID, REVISION, ('healthcare', ), _MAIN_LANGS),
        'M4U_MINI': (MINI_REPO_ID, MINI_REVISION, _FIELDS, _MINI_LANGS),
        'M4U_MINI_EN': (MINI_REPO_ID, MINI_REVISION, _FIELDS, ('en', )),
        'M4U_MINI_ZH': (MINI_REPO_ID, MINI_REVISION, _FIELDS, ('zh', )),
        'M4U_MINI_DE': (MINI_REPO_ID, MINI_REVISION, _FIELDS, ('de', )),
        'M4U_MINI_JA': (MINI_REPO_ID, MINI_REVISION, _FIELDS, ('ja', )),
        'M4U_MINI_AR': (MINI_REPO_ID, MINI_REVISION, _FIELDS, ('ar', )),
        'M4U_MINI_TH': (MINI_REPO_ID, MINI_REVISION, _FIELDS, ('th', )),
    }
    DATASET_URL = {name: '' for name in SPLITS}
    DATASET_MD5 = {name: None for name in SPLITS}

    @classmethod
    def supported_datasets(cls):
        return list(cls.SPLITS)

    def _download(self, repo_id, revision, filename):
        return hf_hub_download(repo_id, filename, repo_type='dataset', revision=revision)

    def _cache_image_bytes(self, image_files, root):
        rel_paths = []
        for item in image_files:
            raw_bytes = item['bytes'] if isinstance(item, dict) else bytes(item)
            rel = f'{hashlib.sha256(raw_bytes).hexdigest()[:16]}{_image_ext(raw_bytes)}'
            target = root / rel
            if not target.is_file():
                tmp = target.with_name(f'{target.stem}.{os.getpid()}.tmp')
                tmp.write_bytes(raw_bytes)
                tmp.replace(target)
            rel_paths.append(rel)
        return rel_paths

    def load_data(self, dataset):
        self.img_root = osp.join(LMUDataRoot(), 'images', 'M4U')
        root = Path(self.img_root)
        root.mkdir(parents=True, exist_ok=True)
        repo_id, revision, fields, langs = self.SPLITS[dataset]

        rows = []
        for field in fields:
            for lang in langs:
                filename = f'data/{field}_{lang}-00000-of-00001.parquet'
                df = pd.read_parquet(self._download(repo_id, revision, filename))
                for _, item in df.iterrows():
                    rel_paths = self._cache_image_bytes(list(item['image_files']), root)
                    opts = [str(opt) for opt in item['options']]
                    rows.append({
                        'index': len(rows),
                        'image_path': rel_paths,
                        'question': str(item['question']).strip(),
                        'options': json.dumps(opts, ensure_ascii=False),
                        'answer': str(item['answer']).strip().upper(),
                        'field': str(item['field']).strip().lower(),
                        'subfield': str(item['subfield']).strip(),
                        'discipline': str(item['discipline']).strip(),
                        'language': str(item['language']).strip().lower(),
                        'cross_lingual': bool(item['cross_lingual']),
                        'category': str(item['field']).strip().lower(),
                    })
        return pd.DataFrame(rows)

    def dump_image(self, line):
        raw = line['image_path']
        rels = [raw] if isinstance(raw, str) else list(raw)
        return [osp.join(self.img_root, rel) for rel in rels]

    def build_prompt(self, line):
        if isinstance(line, numbers.Integral) and not isinstance(line, bool):
            line = self.data.iloc[int(line)]
        paths = self.dump_image(line)
        options = _parse_options(line['options'])
        lang = str(line.get('language', 'en')).strip().lower()
        instruction = PROMPT_INSTRUCTIONS.get(lang, PROMPT_INSTRUCTIONS['en'])
        option_str = '\n'.join(f'{chr(65 + i)}. {opt}' for i, opt in enumerate(options))
        prompt_text = f"{line['question']}\n{option_str}\n{instruction}"

        msgs = []
        used = set()
        cursor = 0
        for match in _IMAGE_TAG_RE.finditer(prompt_text):
            chunk = prompt_text[cursor:match.start()]
            if chunk.strip():
                msgs.append(dict(type='text', value=chunk))
            img_idx = int(match.group(1)) - 1
            if 0 <= img_idx < len(paths):
                msgs.append(dict(type='image', value=paths[img_idx]))
                used.add(img_idx)
            cursor = match.end()
        tail = prompt_text[cursor:]
        if tail.strip():
            msgs.append(dict(type='text', value=tail))

        # Prepend any image whose placeholder tag was omitted (e.g. M4U-mini science_ar row 39).
        missing = [dict(type='image', value=paths[i]) for i in range(len(paths)) if i not in used]
        return missing + msgs

    def _align_metadata(self, data):
        if not hasattr(self, 'data') or not isinstance(self.data, pd.DataFrame) or 'index' not in data:
            return data
        needed = [c for c in ('options', 'answer', 'field', 'subfield', 'language', 'cross_lingual') if c not in data]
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
        for col in ('answer', 'prediction', 'options'):
            if col not in data:
                raise KeyError(f'Missing required column {col!r} in {eval_file}')

        scored = [
            score_sample(pred, ans, _parse_options(opts))
            for pred, ans, opts in zip(data['prediction'], data['answer'], data['options'])
        ]
        cols = [list(col) for col in zip(*scored)] if scored else [[], [], []]
        data['hit'], data['parsed'], data['gt'] = cols
        dump(data, get_intermediate_file_path(eval_file, '_results'))

        groups = [('Overall', data)]
        if 'field' in data:
            fields = data['field'].astype(str).str.strip().str.lower()
            for field in _FIELDS:
                sub = data[fields == field]
                if len(sub):
                    groups.append((f'Field: {field}', sub))
        if 'language' in data:
            langs = data['language'].astype(str).str.strip().str.lower()
            for lang in _MINI_LANGS:
                sub = data[langs == lang]
                if len(sub):
                    groups.append((f'Language: {lang}', sub))
        if 'cross_lingual' in data:
            cl_str = data['cross_lingual'].astype(str).str.strip().str.lower()
            cross = data[cl_str == 'true']
            mono = data[cl_str == 'false']
            if len(cross):
                groups.append(('Cross-lingual', cross))
            if len(mono):
                groups.append(('Monolingual', mono))
        if 'subfield' in data:
            subfields = data['subfield'].astype(str).str.strip()
            for sf in sorted(v for v in set(subfields) if v):
                groups.append((f'Subfield: {sf}', data[subfields == sf]))

        result = pd.DataFrame([{
            'Category': name,
            'N': len(group),
            'Accuracy': float(group['hit'].mean() * 100.0) if len(group) else float('nan'),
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
