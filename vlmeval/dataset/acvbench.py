import base64
import json
import os
import os.path as osp
import re

import numpy as np
import pandas as pd

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, get_logger, load, toliststr
from .image_base import ImageBaseDataset

# ACV-Bench — Adversarial Counting and False-Premise Visual QA.
# 9 hand-built items (4 counting, 3 false-premise, 1 geometry, 1 clock reading),
# single image + one question, short free-form answer, rule-based exact matching.
# Grader is a faithful port of the official evaluator in the dataset repo
# (github.com/xiaoyuanagi/acv-bench, evaluate.py) and of the Codabench scorer.

NEGATIVE_MARKERS = ('none', 'no such', 'no tray', 'no shelf', 'no box', 'not present')
_BOXED_PATTERN = re.compile(r'\\boxed\{([^}]*)\}')
_NUM_PATTERN = re.compile(r'\d+')
_MULTI_NUM_PATTERN = re.compile(r'\d+(,\s*\d+)+')


def normalise_answer(text):
    s = str(text or '').strip().lower()
    s = s.replace('，', ',').replace('、', ',')
    s = re.sub(r'\s+', ' ', s)
    s = re.sub(r'\s*,\s*', ',', s)
    return s.rstrip('.')


def extract_final_answer(model_text):
    text = normalise_answer(model_text)
    boxed = _BOXED_PATTERN.findall(text)
    if boxed:
        return boxed[-1].strip()
    return text


def is_correct(pred, golds):
    text = extract_final_answer(pred)
    if not text:
        return False
    tokens = set(_NUM_PATTERN.findall(text))
    for gold in golds:
        g = normalise_answer(gold)
        if not g:
            continue
        if g in NEGATIVE_MARKERS:
            if any(marker in text for marker in NEGATIVE_MARKERS):
                return True
        elif _MULTI_NUM_PATTERN.fullmatch(g):
            if set(_NUM_PATTERN.findall(g)).issubset(tokens):
                return True
        elif g.isdigit():
            if g in tokens:
                return True
        elif ':' in g:
            if g in text:
                return True
        elif re.search(r'\b' + re.escape(g) + r'\b', text):
            return True
    return False


class ACVBenchDataset(ImageBaseDataset):

    TYPE = 'VQA'
    DATASET_URL = {'ACVBench': ''}
    DATASET_MD5 = {}
    HF_REPO = 'yuntian-cong/acv-bench'
    force_use_dataset_prompt = True

    def load_data(self, dataset):
        data_root = LMUDataRoot()
        os.makedirs(data_root, exist_ok=True)
        tsv_path = osp.join(data_root, f'{dataset}.tsv')

        if osp.exists(tsv_path):
            return load(tsv_path)

        logger = get_logger('ACVBench')
        logger.info(f'Downloading ACVBench from HuggingFace: {self.HF_REPO}')

        from huggingface_hub import snapshot_download
        local_dir = snapshot_download(
            repo_id=self.HF_REPO, repo_type='dataset', allow_patterns=['data/*', 'images/*'])

        items_path = osp.join(local_dir, 'data', 'items.jsonl')
        rows = []
        with open(items_path, encoding='utf-8') as f:
            for idx, line in enumerate(raw for raw in f if raw.strip()):
                item = json.loads(line)
                img_path = osp.join(local_dir, item['image'])
                with open(img_path, 'rb') as img_f:
                    image_b64 = base64.b64encode(img_f.read()).decode('ascii')
                rows.append({
                    'index': idx,
                    'id': item['id'],
                    'image': image_b64,
                    'image_path': item['image'],
                    'subset': item['subset'],
                    'question': item['question'],
                    'answer': '|'.join(item['gold']),
                })

        data = pd.DataFrame(rows)
        dump(data, tsv_path)
        logger.info(f'ACVBench data saved to {tsv_path} ({len(data)} samples)')
        return data

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]

        if self.meta_only:
            tgt_path = toliststr(line['image_path'])
        else:
            tgt_path = self.dump_image(line)

        msgs = [dict(type='image', value=p) for p in (tgt_path if isinstance(tgt_path, list) else [tgt_path])]
        msgs.append(dict(type='text', value=line['question']))
        return msgs

    def evaluate(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        assert 'answer' in data and 'prediction' in data

        hits, preds = [], []
        for i in range(len(data)):
            item = data.iloc[i]
            golds = [g for g in str(item['answer']).split('|') if g]
            pred = extract_final_answer(item['prediction'])
            preds.append(pred)
            hits.append(int(is_correct(pred, golds)))
        data['extracted'] = preds
        data['hit'] = hits

        detail = data.copy()
        if 'image' in detail:
            detail = detail.drop(columns=['image'])
        dump(detail, get_intermediate_file_path(eval_file, '_score'))

        result = {'Overall': np.mean(data['hit']) * 100}
        for subset in sorted(data['subset'].unique()):
            result[subset] = np.mean(data[data['subset'] == subset]['hit']) * 100

        score_df = pd.DataFrame([result], index=['ACVBench'])
        dump(score_df, get_intermediate_file_path(eval_file, '_acc', 'csv'))
        return score_df