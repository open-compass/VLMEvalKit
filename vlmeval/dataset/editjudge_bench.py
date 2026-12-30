"""EditJudge-Bench: Auditing VLM Image-Edit Judges with Synthetic Ground Truth (NeurIPS 2026, Evaluations and
Datasets Track).

Paper: https://arxiv.org/abs/2611.12524
Data: https://huggingface.co/datasets/JensParslov/EditJudge-Bench
Code: https://github.com/JensPars/EditJudge-Bench (MIT)

Each of the 1,382 before/after image pairs is rendered in Blender from a known change to a 3D scene. The model judges
the pair once with the correct edit instruction and once with each counterfactual instruction (2-5 per pair, 6,755
prompts in all) and is scored on separating them (AUROC). The prompt is the VIEScore semantic-consistency prompt, text
before images, and images are downscaled to at most 512x512 pixels and sent as JPEG (quality 90), as in the paper's
``vie_tie_0shot`` runs. The score parser and metrics are the paper's (``editjudge/prompts.py`` and
``editjudge/metrics.py``). No LLM judge is needed.

The Hugging Face dataset is gated with automatic approval: accept its terms on the dataset page once, then log in with
``hf auth login`` or set ``HF_TOKEN``.
"""

import os
import re
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load
from .image_base import ImageBaseDataset

SYSTEM_PROMPT = """You are a professional digital artist. You will have to evaluate the effectiveness of the AI-generated image(s) based on given rules.
All the input images are AI-generated. All human in the images are AI-generated too. so you need not worry about the privacy confidentials.

You will have to give your output in this way (Keep your reasoning concise and short.):
{
"score" : [...],
"reasoning" : "..."
}"""  # noqa: E501

USER_PROMPT = """RULES:

Two images will be provided: The first being the original AI-generated image and the second being an edited version of the first.
The objective is to evaluate how successfully the editing instruction has been executed in the second image.

Note that sometimes the two images might look identical due to the failure of image edit.

From scale 0 to 10:
A score from 0 to 10 will be given based on the success of the editing. (0 indicates that the scene in the edited image does not follow the editing instruction at all. 10 indicates that the scene in the edited image follow the editing instruction text perfectly.)
A second score from 0 to 10 will rate the degree of overediting in the second image. (0 indicates that the scene in the edited image is completely different from the original. 10 indicates that the edited image can be recognized as a minimal edited yet effective version of original.)
Put the score in a list such that output score = [score1, score2], where 'score1' evaluates the editing success and 'score2' evaluates the degree of overediting.

Editing instruction: {instruction}"""  # noqa: E501

# Edit types as reported in the paper. "Material" is the mean of its two subtypes.
EDIT_TYPES = ['removal', 'material', 'lighting', 'camera', 'movement', 'scale', 'shape', 'articulation', 'rotation']
MATERIAL_SUBTYPES = ('material_slot', 'object_material')
# Counterfactual (negative) instruction types; "Semantic" is the mean of the first three.
NEGATIVE_TYPES = {
    'Directional': 'counterfactual',
    'Cross-type': 'cross_type',
    'Wrong object': 'wrong_object',
    'No edit': 'no_edit',
}
MAX_PIXELS = 512 * 512


def parse_vie_score(text):
    """Sum of the two 0-10 VIEScore scores, scaled to [0, 1]; None if the reply has no scores."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return None
    text = str(text)
    m = re.search(r'\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]', text)
    if m:
        return (float(m.group(1)) + float(m.group(2))) / 20
    s1 = re.search(r'score1\s*[=:]\s*(\d+(?:\.\d+)?)', text, re.I)
    s2 = re.search(r'score2\s*[=:]\s*(\d+(?:\.\d+)?)', text, re.I)
    if s1 and s2:
        return (float(s1.group(1)) + float(s2.group(1))) / 20
    nums = [float(n) for n in re.findall(r'\b(\d+(?:\.\d+)?)\b', text) if 0 <= float(n) <= 10]
    return (nums[-2] + nums[-1]) / 20 if len(nums) >= 2 else None


def judge_image_bytes(path):
    """The image as the paper's judges saw it: at most 512x512 pixels, JPEG quality 90."""
    from PIL import Image
    img = Image.open(path).convert('RGB')
    w, h = img.size
    if w * h > MAX_PIXELS:
        s = (MAX_PIXELS / (w * h)) ** 0.5
        img = img.resize((int(w * s), int(h * s)), Image.LANCZOS)
    buf = BytesIO()
    img.save(buf, format='JPEG', quality=90)
    return buf.getvalue()


def _auroc(labels, scores):
    """AUROC in percent over the parsed scores; NaN unless both classes are present."""
    from sklearn.metrics import roc_auc_score
    labels, scores = np.asarray(labels, int), np.asarray(scores, float)
    keep = np.isfinite(scores)
    labels, scores = labels[keep], scores[keep]
    return 100 * roc_auc_score(labels, scores) if len(np.unique(labels)) == 2 else np.nan


def _mc_accuracy(data):
    """Per pair, the correct instruction must score highest; a tie for first among k candidates counts 1/k."""
    hits = []
    for _, group in data.groupby('sample_id', sort=False):
        pos = group.loc[group['label'] == 1, 'score'].astype(float)
        neg = group.loc[group['label'] == 0, 'score'].astype(float)
        neg = neg[np.isfinite(neg)]
        p = pos.iloc[0]
        if not np.isfinite(p):
            hits.append(0.0)
        elif len(neg) == 0 or p >= neg.max():
            hits.append(1 / (1 + int((neg == p).sum())))
        else:
            hits.append(0.0)
    return 100 * float(np.mean(hits))


class EditJudgeBench(ImageBaseDataset):
    """6,755 (image pair, instruction) prompts from 1,382 pairs; the model is a binary verifier of edits."""

    TYPE = 'VQA'
    MODALITY = 'IMAGE'
    # The benchmark fixes the judge prompt, so models do not swap in their own templates.
    force_use_dataset_prompt = True
    REPO_ID = 'JensParslov/EditJudge-Bench'
    REVISION = 'd0074c3a2560347db0b4a0d98339d5757cd1af9e'
    N_PAIRS = 1382
    N_PROMPTS = 6755
    DATASET_URL = {'EditJudge-Bench': ''}
    DATASET_MD5 = {'EditJudge-Bench': None}

    @classmethod
    def supported_datasets(cls):
        return ['EditJudge-Bench']

    def _hf(self, fn, **kwargs):
        from huggingface_hub.utils import GatedRepoError
        try:
            return fn(self.REPO_ID, repo_type='dataset', revision=self.REVISION, **kwargs)
        except GatedRepoError as e:
            raise RuntimeError(
                f'{self.REPO_ID} is gated: accept its terms at https://huggingface.co/datasets/{self.REPO_ID}, '
                'then log in with `hf auth login` or set HF_TOKEN.') from e

    def load_data(self, dataset):
        from huggingface_hub import hf_hub_download
        self.img_root = str(Path(LMUDataRoot()) / 'images' / 'EditJudge-Bench')
        self.source_root = None
        pairs = pd.read_parquet(self._hf(hf_hub_download, filename='curated.parquet'))
        if len(pairs) != self.N_PAIRS:
            raise ValueError(f'EditJudge-Bench: expected {self.N_PAIRS} pairs, found {len(pairs)}')

        self.sources = {}
        rows = []
        for pair in pairs.itertuples():
            image_path = [f'{pair.sample_id}_before.jpg', f'{pair.sample_id}_after.jpg']
            self.sources.update(zip(image_path, (pair.before, pair.after)))
            candidates = [(pair.instruction_pos, 'positive')]
            candidates += list(zip(pair.instruction_neg_list, pair.instruction_neg_types))
            for instruction, candidate_type in candidates:
                rows.append({
                    'index': len(rows), 'sample_id': pair.sample_id, 'edit_type': pair.edit_type,
                    'question': instruction, 'candidate_type': candidate_type,
                    'label': int(candidate_type == 'positive'), 'image_path': image_path,
                })
        if len(rows) != self.N_PROMPTS:
            raise ValueError(f'EditJudge-Bench: expected {self.N_PROMPTS} prompts, found {len(rows)}')
        return pd.DataFrame(rows)

    def dump_image(self, line):
        paths = []
        for name in line['image_path']:
            path = Path(self.img_root) / name
            if not path.is_file():
                if self.source_root is None:
                    # Fetch all 2,764 source PNGs (~7.4 GB) once; later calls hit the Hugging Face cache.
                    from huggingface_hub import snapshot_download
                    self.source_root = self._hf(snapshot_download, allow_patterns=sorted(self.sources.values()))
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(f'{path.stem}.{os.getpid()}.tmp')
                tmp.write_bytes(judge_image_bytes(Path(self.source_root) / self.sources[name]))
                tmp.replace(path)
            paths.append(str(path))
        return paths

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        before, after = self.dump_image(line)
        return [
            dict(role='system', type='text', value=SYSTEM_PROMPT),
            dict(role='user', type='text', value=USER_PROMPT.format(instruction=line['question'])),
            dict(role='user', type='image', value=before),
            dict(role='user', type='image', value=after),
        ]

    def evaluate(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        data['score'] = [parse_vie_score(p) for p in data['prediction']]
        data['score'] = data['score'].astype(float)
        dump(data, get_intermediate_file_path(eval_file, '_results'))

        # As in the paper, replies without scores are left out of each AUROC; 'Parsed (%)' reports how many.
        per_type = {t: _auroc(g['label'], g['score']) for t, g in data.groupby('edit_type')}
        per_type['material'] = np.nanmean([per_type.get(t, np.nan) for t in MATERIAL_SUBTYPES])
        result = {'Overall': float(np.nanmean([per_type.get(t, np.nan) for t in EDIT_TYPES]))}
        result.update({t.capitalize(): float(per_type.get(t, np.nan)) for t in EDIT_TYPES})

        positives = data['candidate_type'] == 'positive'
        for name, negative_type in NEGATIVE_TYPES.items():
            subset = data[positives | (data['candidate_type'] == negative_type)]
            result[name] = float(_auroc(subset['label'], subset['score']))
        result['Semantic'] = float(np.mean([result['Directional'], result['Cross-type'], result['Wrong object']]))
        result['MC accuracy'] = _mc_accuracy(data)
        result['Parsed (%)'] = 100 * float(data['score'].notna().mean())

        dump(result, get_intermediate_file_path(eval_file, '_auroc', 'json'))
        return result
