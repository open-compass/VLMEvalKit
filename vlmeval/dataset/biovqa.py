"""Bio-VQA C3 relative position and OCR control, for non-commercial research.

Rayeed et al., arXiv:2611.05559. Annotations CC BY-NC 4.0; images retain
source dataset terms. Only the two named full subsets are implemented.
"""

import hashlib
import os
import re
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load
from .image_base import ImageBaseDataset

REPO = 'imageomics/Bio-VQA'
REVISION = 'c969ba5ce23a98c1b3992fd31229b6c0ad0a0'
URL = f'https://huggingface.co/datasets/{REPO}/tree/{REVISION}'
DIRECTIONS = ('right', 'bottom-right', 'bottom', 'bottom-left', 'left', 'top-left', 'top',
              'top-right')
SPECS = {
    'BioVQA_RelativePosition':
    ('Relative_Position', 1000, '18b3a04bdf5770a38e8f5df0964a2a81e1055d900bd9c574b50c0189d49ea694',
     '9a23b9eefc172790ca482bfde3d12563e8918ee29f39945c3cd87dc8f04c4fcc'),
    'BioVQA_OCR': ('OCR', 522, '63b7babbee816c4b8a512030ab9cc320b7412ac7b38c0d12ffd4955a384878c0',
                   'a053ca76511b4736c8974780ede3474b5aab5eca7837e8f7e07db7837654545d'),
}


def verify_hash(path, expected):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f'Bio-VQA checksum mismatch: {Path(path).name}')


def parse_answer(value, kind):
    if not isinstance(value, str):
        return ''
    value = value.strip()
    if kind == 'OCR':
        code = value.upper()
        return code if re.fullmatch(r'A[0-9]{11}', code) else ''
    value = re.sub(r'[^a-z]+', '-', value.lower()).strip('-')
    return value if value in DIRECTIONS else ''


def write_image(payload, dest):
    if dest.is_file() and hashlib.sha256(
            dest.read_bytes()).digest() == hashlib.sha256(payload).digest():
        return
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as handle:
        tmp = Path(handle.name)
        handle.write(payload)
    try:
        with Image.open(tmp) as img:
            if img.format != 'JPEG':
                raise ValueError('Unexpected non-JPEG member')
            img.verify()
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def load_subset(csv_path, archive, root, dataset):
    kind, count, _, _ = SPECS[dataset]
    data = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    required = {'question', 'answer', 'image_zip', 'image_in_zip'}
    if not required <= set(
            data.columns) or len(data) != count or data.image_in_zip.nunique() != count:
        raise ValueError('Unexpected Bio-VQA annotation inventory')
    expected_archive = f'C3_{kind}_000.zip'
    if set(data.image_zip) != {expected_archive}:
        raise ValueError('Unexpected Bio-VQA image shard')
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    with zipfile.ZipFile(archive) as z:
        if len(z.namelist()) != count or set(z.namelist()) != set(data.image_in_zip):
            raise ValueError('Annotation/image inventory mismatch')
        for i, row in enumerate(data.to_dict('records')):
            member = row['image_in_zip']
            if not re.fullmatch(r'[A-Za-z0-9_.()-]+\.jpg', member):
                raise ValueError('Unsafe Bio-VQA archive member')
            answer = parse_answer(row['answer'], kind)
            if not answer or not row['question'].strip():
                raise ValueError('Missing or malformed Bio-VQA annotation')
            # Source OCR filenames encode the exact answer. Never expose them in prompts.
            index = f'{kind.lower()}-{i:06d}'
            dest = root / f'{index}.jpg'
            write_image(z.read(member), dest)
            rows.append(
                dict(index=index, question=row['question'], answer=answer, image_path=str(dest)))
    return pd.DataFrame(rows)


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def char_accuracy(gold, pred):
    return sum(sum(x == y for x, y in zip(g, p)) for g, p in zip(gold, pred)) / sum(map(len, gold))


def score_predictions(data, kind):
    data = data.copy()
    if data.empty or not {'answer', 'prediction'} <= set(data.columns):
        raise ValueError('Bio-VQA expects nonempty answer and prediction columns')
    gold = [parse_answer(x, kind) for x in data.answer]
    if not all(gold):
        raise ValueError('Malformed Bio-VQA reference answer')
    pred = [parse_answer(x, kind) for x in data.prediction]
    data['parsed_prediction'] = pred
    data['hit'] = [int(g == p) for g, p in zip(gold, pred)]
    result = {
        'Overall': 100 * float(data.hit.mean()),
        'ParseRate': 100 * sum(bool(p) for p in pred) / len(pred)
    }
    if kind == 'OCR':
        # Fixed common prefix of the pinned complete OCR control; not recomputed on a model-dependent subset.
        prefix_len = 6
        gs, ps = [g[prefix_len:] for g in gold], [p[prefix_len:] for p in pred]
        result['SuffixExact'] = 100 * sum(g == p for g, p in zip(gs, ps)) / len(gs)
        result['SuffixCharAccuracy'] = 100 * char_accuracy(gs, ps)
        result['CharAccuracy'] = 100 * char_accuracy(gold, pred)
        result['CER'] = 100 * sum(edit_distance(g, p)
                                  for g, p in zip(gold, pred)) / sum(map(len, gold))
    else:
        errors = []
        for g, p in zip(gold, pred):
            if not p:
                errors.append(180)
            else:
                d = abs(DIRECTIONS.index(g) - DIRECTIONS.index(p)) * 45
                errors.append(min(d, 360 - d))
        data['angular_error'] = errors
        result['MeanAngularErrorAll'] = sum(errors) / len(errors)
        result['Within45All'] = 100 * sum(e <= 45 for e in errors) / len(errors)
        by_direction = data.assign(gold=gold).groupby('gold').hit.mean()
        result['BalancedAccuracy'] = 100 * float(by_direction.mean())
        result['MajorityBaseline'] = 100 * pd.Series(gold).value_counts(
            normalize=True).max().item()
        result['LiftOverMajority'] = result['Overall'] - result['MajorityBaseline']
    return data, result


class _BioVQABase(ImageBaseDataset):
    TYPE = 'VQA'
    DEFAULT_JUDGE_MODEL = 'exact_matching'
    PASS_K_HIT_COL = 'hit'
    PASS_K_DETAIL_FORMAT = 'csv'
    KIND = None

    def load_data(self, dataset):
        kind, _, csv_hash, zip_hash = SPECS[dataset]
        csv_path = hf_hub_download(
            REPO, f'C3/C3_{kind}.csv', repo_type='dataset', revision=REVISION)
        archive = hf_hub_download(
            REPO, f'C3/C3_{kind}_000.zip', repo_type='dataset', revision=REVISION)
        verify_hash(csv_path, csv_hash)
        verify_hash(archive, zip_hash)
        return load_subset(csv_path, archive,
                           Path(LMUDataRoot()) / 'images' / dataset / REVISION, dataset)

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        return [dict(type='image', value=path)
                for path in self.dump_image(line)] + [dict(type='text', value=line['question'])]

    @classmethod
    def evaluate(cls, eval_file, **judge_kwargs):
        data, result = score_predictions(load(eval_file), cls.KIND)
        dump(data, get_intermediate_file_path(eval_file, '_results', 'csv'))
        dump(result, get_intermediate_file_path(eval_file, '_score', 'json'))
        return result


class BioVQARelativePosition(_BioVQABase):
    KIND = 'Relative_Position'
    DATASET_URL = {'BioVQA_RelativePosition': URL}


class BioVQAOCR(_BioVQABase):
    KIND = 'OCR'
    DATASET_URL = {'BioVQA_OCR': URL}
