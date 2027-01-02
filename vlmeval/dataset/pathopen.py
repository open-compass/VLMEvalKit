"""PathOPEN original-image MCQ and yes/no evaluation (research use only).

Dataset: Naeem et al., arXiv:2611.27469; Zenodo: 10.5281/zenodo.24358341.
The Hugging Face original-image configuration is CC BY 4.0.
"""

import hashlib
import os
import random
import re
import tempfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load
from .image_base import ImageBaseDataset

HF_REPO = 'xuzhl/PathOPEN'
HF_REVISION = 'fd7e3158f0b81dd3bde0976ae4a8bfe1d130bd80'
ORIGINALS_FILE = 'data/originals.parquet'
ORIGINALS_SHA256 = 'ab06e8da001dfab840d64dea67e20fbf692d6c2cf268a6c7b69a0a6e94851d2f'
DATASET_URL = f'https://huggingface.co/datasets/{HF_REPO}/tree/{HF_REVISION}'
LETTERS = 'ABCDE'
EXPECTED_IMAGES = 229
EXPECTED_CASES = 155


def normalize(text):
    return ' '.join(str(text).casefold().split()).rstrip('.')


def parse_mcq(response, options):
    """Return a single letter only for an unambiguous commitment.

    Unlike the upstream tolerant fuzzy parser this deliberately does not score
    token-overlap, arbitrary letter mentions or contradictory replies.
    """
    if not isinstance(response, str):
        return None
    text = re.sub(r'<think>.*?</think>', '', response, flags=re.S | re.I).strip()
    text = text.strip('*_` ').strip()
    text = re.sub(r'^\\boxed\{([A-Ea-e])\}$', r'\1', text)
    m = re.fullmatch(
        r'(?:the\s+)?(?:final\s+)?(?:answer\s*(?:is\s*|:\s*)|option\s+|choice\s+)?'
        r'\(?([A-Ea-e])\)?[.)!:]?',
        text,
        flags=re.I)
    if m:
        return m.group(1).upper()
    labeled = re.fullmatch(r'\(?([A-Ea-e])\s*[.):]\s*(.+)', text, flags=re.S)
    if labeled:
        letter = labeled.group(1).upper()
        if normalize(labeled.group(2)) == normalize(options[LETTERS.index(letter)]):
            return letter
        return None
    matches = [letter for letter, option in zip(LETTERS, options) if normalize(text) == normalize(option)]
    return matches[0] if len(matches) == 1 else None


def parse_yn(response):
    if not isinstance(response, str):
        return None
    text = re.sub(r'<think>.*?</think>', '', response, flags=re.S | re.I).strip()
    text = text.strip('*_` ').strip()
    m = re.fullmatch(r'(?:the\s+)?(?:final\s+)?(?:answer\s*(?:is\s*|:\s*))?'
                     r'(yes|no)[.!]?', text, flags=re.I)
    return m.group(1).capitalize() if m else None


def make_row(record, image_path, kind, shuffle_seed=None):
    image_id = record['image_id']
    if not re.fullmatch(r'img_pathopen_\d+_\d+', image_id):
        raise ValueError('Invalid source image ID')
    out = dict(index=image_id,
               image_path=str(image_path),
               case_id=int(record['case_id']),
               category=record['organ'],
               magnification=record['magnification'],
               pathology_category=record['categorization'])
    if kind == 'mcq':
        mcq = record['mcq']
        opts = mcq['options']
        key = re.fullmatch(r'Option ([1-5])', mcq['answer_key'].strip())
        if len(opts) != 5 or any(not isinstance(x, str) or not x.strip() for x in opts) or not key:
            raise ValueError(f'Invalid MCQ record: {image_id}')
        if len({normalize(x) for x in opts}) != 5:
            raise ValueError(f'Ambiguous duplicate options: {image_id}')
        correct = int(key.group(1)) - 1
        if shuffle_seed is not None:
            order = list(range(5))
            random.Random(f'{image_id}::{shuffle_seed}').shuffle(order)
            opts = [opts[i] for i in order]
            correct = order.index(correct)
        out.update(question=mcq['question'], answer=LETTERS[correct])
        out.update(zip(LETTERS, opts))
    elif kind == 'yn':
        question = record['closed_ended']
        answer = question['answer'].strip().capitalize()
        if answer not in ('Yes', 'No'):
            raise ValueError(f'Invalid yes/no record: {image_id}')
        out.update(question=question['question'], answer=answer)
    else:
        raise ValueError(f'Unknown PathOPEN format: {kind}')
    if not isinstance(out['question'], str) or not out['question'].strip():
        raise ValueError(f'Missing question: {image_id}')
    return out


def write_image(record, root):
    image_id = record['image_id']
    if not re.fullmatch(r'img_pathopen_\d+_\d+', image_id):
        raise ValueError('Invalid source image ID')
    filename = record['original_filename']
    if not re.fullmatch(re.escape(image_id) + r'_orig\.(?:jpg|jpeg|png)', filename, flags=re.I):
        raise ValueError(f'Unexpected original filename: {image_id}')
    payload = record['image']['bytes']
    if not isinstance(payload, bytes) or not payload:
        raise ValueError(f'Missing original image: {image_id}')
    dest = root / filename
    if dest.is_file() and hashlib.sha256(dest.read_bytes()).digest() == hashlib.sha256(payload).digest():
        return dest
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as handle:
        tmp = Path(handle.name)
        handle.write(payload)
    try:
        with Image.open(tmp) as im:
            im.verify()
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def load_originals(source, root, kind, shuffle_seed=None):
    """Read one bounded record batch at a time; keep source images unmodified."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for batch in pq.ParquetFile(source).iter_batches(batch_size=8):
        for record in batch.to_pylist():
            path = write_image(record, root)
            rows.append(make_row(record, path, kind, shuffle_seed=shuffle_seed))
    data = pd.DataFrame(rows)
    if len(data) != EXPECTED_IMAGES or data['index'].nunique() != EXPECTED_IMAGES:
        raise ValueError('PathOPEN original-image inventory mismatch')
    if data['case_id'].nunique() != EXPECTED_CASES or data['case_id'].isin([9, 79]).any():
        raise ValueError('PathOPEN case inventory mismatch')
    return data


class _PathOPENBase(ImageBaseDataset):
    DEFAULT_JUDGE_MODEL = 'exact_matching'
    PASS_K_HIT_COL = 'hit'
    PASS_K_DETAIL_FORMAT = 'csv'
    KIND = None

    def load_data(self, dataset):
        source = hf_hub_download(repo_id=HF_REPO, repo_type='dataset', revision=HF_REVISION, filename=ORIGINALS_FILE)
        digest = hashlib.sha256()
        with open(source, 'rb') as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(chunk)
        if digest.hexdigest() != ORIGINALS_SHA256:
            raise ValueError('PathOPEN pinned parquet checksum mismatch')
        root = Path(LMUDataRoot()) / 'images' / 'PathOPEN' / HF_REVISION
        seed = 1 if dataset == 'PathOPEN_MCQ_Shuffle1' else None
        return load_originals(source, root, self.KIND, shuffle_seed=seed)

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        msg = [dict(type='image', value=path) for path in self.dump_image(line)]
        prompt = str(line['question'])
        if self.KIND == 'mcq':
            prompt += '\n' + '\n'.join(f'{key}. {line[key]}' for key in LETTERS)
            prompt += '\nAnswer with only the option letter (A, B, C, D, or E).'
        else:
            prompt += '\nAnswer only Yes or No.'
        return msg + [dict(type='text', value=prompt)]

    @classmethod
    def evaluate(cls, eval_file, **judge_kwargs):
        data = load(eval_file).copy()
        if 'answer' not in data or 'prediction' not in data:
            raise ValueError('PathOPEN requires answer and prediction columns')
        if data.empty:
            raise ValueError('Cannot evaluate an empty prediction table')
        hits, parsed = [], []
        for _, row in data.iterrows():
            if cls.KIND == 'mcq':
                answer = str(row['answer']).strip().upper()
                if answer not in LETTERS or len(answer) != 1:
                    raise ValueError('Invalid gold choice')
                pred = parse_mcq(row['prediction'], [row[key] for key in LETTERS])
            else:
                answer = str(row['answer']).strip().capitalize()
                if answer not in ('Yes', 'No'):
                    raise ValueError('Invalid gold yes/no answer')
                pred = parse_yn(row['prediction'])
            parsed.append(pred)
            hits.append(int(pred == answer))
        data['parsed_prediction'] = parsed
        data['hit'] = hits
        result = {
            'Overall': 100 * float(data['hit'].mean()),
            'ParseRate': 100 * float(data['parsed_prediction'].notna().mean())
        }
        if cls.KIND == 'mcq':
            result['AboveChance'] = result['Overall'] - 20.0
        for column, prefix in [('category', 'Organ'), ('magnification', 'Magnification'),
                               ('pathology_category', 'Pathology')]:
            if column in data:
                for label, group in data.groupby(column, dropna=False):
                    result[f'{prefix}:{label}'] = 100 * float(group['hit'].mean())
        dump(data, get_intermediate_file_path(eval_file, '_results', 'csv'))
        dump(result, get_intermediate_file_path(eval_file, '_score', 'json'))
        return result


class PathOPENMCQ(_PathOPENBase):
    TYPE = 'MCQ'
    KIND = 'mcq'
    DATASET_URL = {'PathOPEN_MCQ': DATASET_URL, 'PathOPEN_MCQ_Shuffle1': DATASET_URL}


class PathOPENYesNo(_PathOPENBase):
    TYPE = 'Y/N'
    KIND = 'yn'
    DATASET_URL = {'PathOPEN_YN': DATASET_URL}
