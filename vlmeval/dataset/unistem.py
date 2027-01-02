"""UniSTEM U2 simulated electron microscopy structure prediction.

Kong et al., arXiv:2611.40639. For academic/non-commercial evaluation only;
source acquisition/annotation licenses take precedence. No source images are bundled.
"""

import hashlib
import json
import math
import os
import re
import statistics
import tempfile
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load
from .image_base import ImageBaseDataset

REPO = 'LeonardoKong/UniSTEM-bench'
REVISION = 'c4acda869faeda92247be512ae5d9e36b175fd8a'
SHA256 = '213c81d5b1d748420626966d9c2e1ab63033ffd3bf3b2ec67f71f91e4e6355fd'
ARCHIVE = 'UniSTEM-bench.zip'
MANIFEST_SUFFIX = 'u2_structure/splits/val_manifest.json'
COUNT = 4392
LATTICE = ('a', 'b', 'c', 'alpha', 'beta', 'gamma')
KEYS = {'formula', 'z_orientation', *LATTICE}
MODES = {'ABF', 'ADF', 'BF', 'HAADF'}


def verify_hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise ValueError('UniSTEM archive checksum mismatch')


def formula_counts(value):
    if not isinstance(value, str) or not value or len(value) > 256:
        return None
    tokens = re.findall(r'[A-Z][a-z]?|[0-9]+|[()]', value)
    if ''.join(tokens) != value:
        return None
    stack = [Counter()]
    i = 0
    while i < len(tokens):
        token = tokens[i]
        i += 1
        if token == '(':
            stack.append(Counter())
            continue
        if token == ')':
            if len(stack) == 1 or not stack[-1]:
                return None
            group = stack.pop()
        elif re.fullmatch(r'[A-Z][a-z]?', token):
            group = Counter({token: 1})
        else:
            return None
        n = 1
        if i < len(tokens) and tokens[i].isdigit():
            n = int(tokens[i])
            i += 1
            if n <= 0 or n > 1000000:
                return None
        for e, c in group.items():
            stack[-1][e] += n * c
    return dict(stack[0]) if len(stack) == 1 and stack[0] else None


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Repeated JSON key')
        result[key] = value
    return result


def parse_structure(value):
    """Require one unambiguous complete JSON object; no prose or guessed fields."""
    if not isinstance(value, str) or len(value) > 4096:
        return None
    value = value.strip()
    fenced = re.fullmatch(r'```(?:json)?\s*([\s\S]*?)\s*```', value, flags=re.I)
    if fenced:
        value = fenced.group(1)
    try:
        data = json.loads(value, object_pairs_hook=unique_object)
        if not isinstance(data, dict) or set(data) != KEYS or formula_counts(
                data['formula']) is None:
            return None
        for k in LATTICE:
            v = data[k]
            if type(v) not in (float, int) or not math.isfinite(v) or v <= 0 or (k in LATTICE[3:]
                                                                                 and v >= 180):
                return None
        z = data['z_orientation']
        if not isinstance(z, list) or len(z) not in (3, 4) or not any(z):
            return None
        if any(type(x) is not int or abs(x) > 1000000 for x in z):
            return None
    except (ValueError, TypeError, OverflowError):
        return None
    return data


def angle(a, b):
    if len(a) != len(b):
        return None
    dot = sum(x * y for x, y in zip(a, b))
    norms = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return math.degrees(math.acos(max(-1., min(1., dot / norms))))


def safe_member(name):
    if not isinstance(name, str) or '\\' in name:
        raise ValueError('Invalid image member')
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or not re.fullmatch(r'[A-Za-z0-9_.()/+-]+\.png', name):
        raise ValueError('Invalid image member')
    return name


def write_png(payload, path):
    if path.is_file() and hashlib.sha256(
            path.read_bytes()).digest() == hashlib.sha256(payload).digest():
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        handle.write(payload)
    try:
        with Image.open(tmp) as im:
            if im.format != 'PNG':
                raise ValueError('Unexpected non-PNG input')
            im.verify()
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_u2(archive, root, expected=COUNT):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        manifests = [n for n in names if n.endswith(MANIFEST_SUFFIX)]
        if len(manifests) != 1 or len(set(names)) != len(names):
            raise ValueError('Unexpected UniSTEM archive inventory')
        manifest = manifests[0]
        stem = manifest[:-len(MANIFEST_SUFFIX)] + 'u2_structure/images/'
        source = json.loads(z.read(manifest))
        if len(source) != expected or len({r['image'] for r in source}) != expected:
            raise ValueError('Unexpected UniSTEM U2 manifest inventory')
        for i, item in enumerate(source):
            name = stem + safe_member(item['image'])
            if name not in z.NameToInfo:
                raise ValueError('Missing UniSTEM image')
            gold = parse_structure(item['gt_structure'])
            if gold is None or gold['formula'] != item['gt_formula'] or gold[
                    'z_orientation'] != item['gt_z_orientation']:
                raise ValueError('Inconsistent ground-truth structure')
            if item['mode'] not in MODES or not item['prompt'].startswith('<image>\n'):
                raise ValueError('Unexpected UniSTEM prompt or mode')
            index = f'u2-{i:06d}'
            path = root / f'{index}.png'
            write_png(z.read(name), path)
            rows.append(
                dict(
                    index=index,
                    image_path=str(path),
                    question=item['prompt'][len('<image>\n'):],
                    answer=json.dumps(gold, separators=(',', ':')),
                    sample_id=str(item['sample_id']),
                    mode=item['mode'],
                    zone_axis=str(item['zone_axis'])))
    return pd.DataFrame(rows)


def score_predictions(data):
    data = data.copy()
    if data.empty or not {'answer', 'prediction'} <= set(data.columns):
        raise ValueError('UniSTEM requires nonempty answer and prediction columns')
    details = []
    for _, row in data.iterrows():
        gt = parse_structure(row['answer'])
        if gt is None:
            raise ValueError('Malformed ground truth')
        pred = parse_structure(row['prediction'])
        detail = {
            'valid_json': int(pred is not None),
            'hit': 0,
            'element_set_hit': 0,
            'lattice_median_rel_error': None,
            'orientation_angle_deg': None
        }
        if pred is not None:
            detail['hit'] = int(pred['formula'] == gt['formula'])
            detail['element_set_hit'] = int(
                set(formula_counts(pred['formula'])) == set(formula_counts(gt['formula'])))
            for k in LATTICE:
                detail[f'rel_error_{k}'] = abs(pred[k] - gt[k]) / abs(gt[k])
            detail['lattice_median_rel_error'] = statistics.median(detail[f'rel_error_{k}']
                                                                   for k in LATTICE)
            detail['orientation_angle_deg'] = angle(pred['z_orientation'], gt['z_orientation'])
        details.append(detail)
    for k, v in pd.DataFrame(details).items():
        data[k] = v.to_list()
    valid = data[data.valid_json == 1]
    orient = pd.to_numeric(data.orientation_angle_deg, errors='coerce').dropna()
    result = {
        'Overall': 100 * float(data.hit.mean()),
        'JSONValidRate': 100 * float(data.valid_json.mean()),
        'ElementSetAccuracyAll': 100 * float(data.element_set_hit.mean()),
        'OrientationCoverage': 100 * len(orient) / len(data)
    }
    if len(valid):
        result['FormulaExactValid'] = 100 * float(valid.hit.mean())
        result['ElementSetAccuracyValid'] = 100 * float(valid.element_set_hit.mean())
        result['LatticeMedianRelativeErrorValid'] = float(valid.lattice_median_rel_error.median())
        for k in LATTICE:
            result[f'LatticeMedianRelError:{k}'] = float(valid[f'rel_error_{k}'].median())
    if len(orient):
        result['OrientationMedianAngleValid'] = float(orient.median())
    for column in ('mode', 'zone_axis'):
        if column in data:
            for group, sub in data.groupby(column):
                result[f'FormulaAccuracy:{column}:{group}'] = 100 * float(sub.hit.mean())
    return data, result


class UniSTEMU2(ImageBaseDataset):
    TYPE = 'VQA'
    DEFAULT_JUDGE_MODEL = 'exact_matching'
    PASS_K_HIT_COL = 'hit'
    PASS_K_DETAIL_FORMAT = 'csv'
    DATASET_URL = {'UniSTEM_U2': f'https://huggingface.co/datasets/{REPO}/tree/{REVISION}'}

    def load_data(self, dataset):
        archive = hf_hub_download(REPO, ARCHIVE, repo_type='dataset', revision=REVISION)
        verify_hash(archive)
        return load_u2(archive, Path(LMUDataRoot()) / 'images' / dataset / REVISION)

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        return [dict(type='image', value=path)
                for path in self.dump_image(line)] + [dict(type='text', value=line['question'])]

    @classmethod
    def evaluate(cls, eval_file, **judge_kwargs):
        data, result = score_predictions(load(eval_file))
        dump(data, get_intermediate_file_path(eval_file, '_results', 'csv'))
        dump(result, get_intermediate_file_path(eval_file, '_score', 'json'))
        return result
