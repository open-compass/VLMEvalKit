"""Image-mode DominoBench, https://huggingface.co/datasets/emilioferrara/DominoBench.

Prompts and parsing adapted from revision ae78fecced8f8344b3017c1ad8c356920dd1a661.
No simulator or LLM judge is needed.
"""

import json
import math
import re
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from tqdm import tqdm

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load
from vlmeval.smp.status_report import flatten_summary_metrics, is_number
from .image_base import ImageBaseDataset

SYSTEM = """You are solving a physics puzzle about a chain reaction.

The scene is a 2D side view. Distances are in grid units (1 grid square = 1 unit). Gravity points down at 9.81 units/s^2.
Rules of this world:
{assumptions}

Work through the chain of events step by step and check any quantity that could change the outcome. List the assumptions you rely on.
Finish with your final answer as a JSON object in a ```json code block, with exactly these keys:
  "answer": an object mapping every person's letter to "dies" or "survives"
  "p_dies": an object mapping every person's letter to your probability (0 to 1) that they die
  "deciding_factors": one or two sentences naming what decided the outcome
The JSON block must be the last thing you write."""  # noqa: E501

FENCE = re.compile(r'```(?:json)?\s*(\{.*?\})\s*```', re.S)


def _candidates(text):
    yield from reversed(FENCE.findall(text))
    depth, end = 0, None
    for i in range(len(text) - 1, -1, -1):
        if text[i] == '}':
            if depth == 0:
                end = i
            depth += 1
        elif text[i] == '{' and depth:
            depth -= 1
            if depth == 0 and end is not None:
                yield text[i:end + 1]
                end = None


def parse_prediction(text, people):
    """Official final-JSON extraction and fate/probability normalization."""
    for candidate in _candidates(text or ''):
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        answer = obj.get('answer')
        if not isinstance(answer, dict):
            continue
        normalized = {}
        for key, value in answer.items():
            key = str(key).strip().upper()[:1]
            value = str(value).strip().lower()
            if value.startswith(('die', 'dead', 'kill')):
                value = 'dies'
            elif value.startswith(('surv', 'live', 'alive', 'safe')):
                value = 'survives'
            normalized[key] = value
        missing = [person for person in people if person not in normalized]
        probabilities = {}
        raw_probabilities = obj.get('p_dies') or {}
        # Malformed optional confidence data must not abort the whole evaluation.
        if isinstance(raw_probabilities, dict):
            for key, value in raw_probabilities.items():
                try:
                    probabilities[str(key).strip().upper()[:1]] = min(1.0, max(0.0, float(value)))
                except (TypeError, ValueError):
                    pass
        return {
            'answer': normalized, 'p_dies': probabilities,
            'deciding_factors': str(obj.get('deciding_factors', '')),
            'ok': not missing and all(normalized[p] in ('dies', 'survives') for p in people),
            'error': f'missing {missing}' if missing else None,
        }
    return {'answer': {}, 'p_dies': {}, 'deciding_factors': '', 'ok': False, 'error': 'no JSON answer found'}


class DominoBench(ImageBaseDataset):
    """124 (default), 1K (854), or 38 items, each with cumulative H0–H3 hints."""

    TYPE = 'VQA'
    force_use_dataset_prompt = True
    PASS_K_HIT_COL = 'correct_item'
    PASS_K_DETAIL_FORMAT = 'tsv'
    REPO_ID = 'emilioferrara/DominoBench'
    REVISION = 'ae78fecced8f8344b3017c1ad8c356920dd1a661'
    SIZES = {'124': ('dominobench1k', 124), '1K': ('dominobench1k', 854), '38': ('m1', 38)}

    @classmethod
    def supported_datasets(cls):
        """Names combine dataset size with a cumulative hint level.

        DominoBench and DominoBench_124 both select the main 124-item / 62-pair subset.
        DominoBench_1K selects all 854 released items / 427 pairs after filtering;
        DominoBench_38 selects the small 38-item / 19-pair test set.
        No suffix means H0 (unaided). _H1 adds a quantitative nudge; _H2 also identifies
        the deciding step; _H3 additionally supplies the deciding calculation and quantities.
        Hint levels keep the same images, questions and answers within each size.
        Thus 20 registered names cover 12 distinct size x hint combinations, including aliases:
        DominoBench == DominoBench_H0 == DominoBench_124 == DominoBench_124_H0.
        """
        names = ['DominoBench'] + [f'DominoBench_{size}' for size in cls.SIZES]
        return names + [f'{name}_H{rung}' for name in names for rung in range(4)]

    @classmethod
    def _variant(cls, dataset):
        if dataset not in cls.supported_datasets():
            raise ValueError(f'Unknown DominoBench dataset: {dataset}')
        parts = dataset.split('_')
        rung = int(parts.pop()[1:]) if parts[-1].startswith('H') else 0
        size = parts[-1] if len(parts) > 1 else '124'
        return size, rung

    @classmethod
    def _prepare_files(cls, files):
        """Copy only missing resources from the shared HF cache to LMUData."""
        missing = [(remote, Path(local)) for remote, local in files if not Path(local).is_file()]
        if not missing:
            return

        def prepare_file(file):
            remote, local = file
            cached = hf_hub_download(
                repo_id=cls.REPO_ID, repo_type='dataset', revision=cls.REVISION, filename=remote,
            )
            local.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cached, local)

        with ThreadPoolExecutor(max_workers=16) as executor:
            list(tqdm(executor.map(prepare_file, missing), total=len(missing), desc='Preparing DominoBench'))

    def load_data(self, dataset):
        size, self.rung = self._variant(dataset)
        subdir, expected = self.SIZES[size]
        root = Path(LMUDataRoot()) / 'DominoBench'
        self.img_root = str(Path(LMUDataRoot()) / 'images' / 'DominoBench')
        prefix = f'data/{subdir}'
        index_file = root / subdir / 'index.json'
        weights_file = root / 'dominobench1k' / 'dominoscore_weights.json'
        files = [(f'{prefix}/index.json', index_file),
                 ('data/dominobench1k/dominoscore_weights.json', weights_file)]
        pairs_file = root / 'dominobench1k' / 'dominobench124_pairs.json'
        if size == '124':
            files.append(('data/dominobench1k/dominobench124_pairs.json', pairs_file))
        self._prepare_files(files)
        entries = load(str(index_file))
        if size == '124':
            pairs = set(load(str(pairs_file))['pairs'])
            entries = [entry for entry in entries if int(entry['item_id'].split('-')[2]) in pairs]
        if len(entries) != expected or len({entry['item_id'] for entry in entries}) != expected:
            raise ValueError(f'{dataset}: expected {expected} unique items, found {len(entries)}')
        ids = {entry['item_id'] for entry in entries}
        if any(entry['twin_id'] not in ids for entry in entries):
            raise ValueError(f'{dataset}: incomplete twin pairs')

        files = []
        for entry in entries:
            files.append((f"{prefix}/{entry['json']}", root / subdir / entry['json']))
            files.append((f"{prefix}/{entry['image']}", Path(self.img_root) / Path(entry['image']).name))
        self._prepare_files(files)
        self.weights = load(str(weights_file))['weights']
        rows = []
        for entry in entries:
            item = load(str(root / subdir / entry['json']))
            rows.append({
                'index': item['item_id'], 'twin_id': item['twin_id'], 'question': item['question'],
                'image_path': str(Path(entry['image']).name),
                'answer': json.dumps(item['answer']), 'assumptions': json.dumps(item['assumptions']),
                'hints': json.dumps(item['hints']), 'category': entry['flipped_host'],
                'deciding_stage': item['deciding']['stage'],
                'flipped_agents': json.dumps(item['deciding']['flipped_agents']),
            })
        return pd.DataFrame(rows)

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        people = ', '.join(sorted(json.loads(line['answer'])))
        parts = [
            'The attached picture shows the scene, drawn on a grid (1 square = 1 unit), with a legend for materials.',
            f'People in the scene: {people}.', f"Question: {line['question']}",
        ]
        hints = json.loads(line['hints'])
        parts.extend('Hint: ' + hints[f'H{rung}'] for rung in range(1, self.rung + 1))
        system = SYSTEM.format(assumptions='\n'.join(f'- {a}' for a in json.loads(line['assumptions'])))
        return [
            dict(role='system', type='text', value=system),
            dict(role='user', type='image', value=self.dump_image(line)[0]),
            dict(role='user', type='text', value='\n\n'.join(parts)),
        ]

    @staticmethod
    def _metrics(records):
        agents = [value for record in records for value in record['correct_agents'].values()]
        flipped = [record['correct_agents'][a] for record in records for a in record['flipped_agents']]
        twins = {record['item_id']: record for record in records}
        pairs = {tuple(sorted((record['item_id'], record['twin_id']))) for record in records}
        both = [twins[a]['correct_item'] and twins[b]['correct_item'] for a, b in pairs
                if a in twins and b in twins]
        brier = [(record['parsed']['p_dies'][a] - float(truth == 'dies')) ** 2
                 for record in records for a, truth in record['truth'].items()
                 if a in record['parsed']['p_dies']]
        return {
            'n': len(records), 'item_acc': sum(r['correct_item'] for r in records) / len(records),
            'agent_acc': sum(agents) / max(len(agents), 1),
            'flipped_acc': sum(flipped) / max(len(flipped), 1),
            'pair_consistency': sum(both) / max(len(both), 1), 'n_pairs': len(both),
            'brier': sum(brier) / len(brier) if brier else None,
            'parse_fail': sum(not r['parsed']['ok'] for r in records) / len(records),
        }

    def evaluate(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        if 'prediction' not in data:
            raise ValueError('DominoBench predictions must include a prediction column')
        data['index'] = data['index'].astype(str)
        if data['index'].duplicated().any() or set(data['index']) != set(self.data['index'].astype(str)):
            raise ValueError('DominoBench requires exactly one prediction for every dataset item')
        meta = self.data.set_index('index')
        records = []
        groups = defaultdict(list)
        for _, row in data.iterrows():
            item = meta.loc[row['index']]
            truth = json.loads(item['answer'])
            response = '' if pd.isna(row['prediction']) else str(row['prediction'])
            parsed = parse_prediction(response, sorted(truth))
            correct = {a: parsed['answer'].get(a) == value for a, value in truth.items()}
            record = {
                'item_id': row['index'], 'twin_id': item['twin_id'], 'truth': truth, 'parsed': parsed,
                'correct_agents': correct, 'correct_item': parsed['ok'] and all(correct.values()),
                'flipped_agents': json.loads(item['flipped_agents']), 'category': item['category'],
            }
            records.append(record)
            groups[item['category']].append(record)
        overall = dict(category='Overall', **self._metrics(records))
        by_stage = {stage: self._metrics(group) for stage, group in sorted(groups.items())}
        # The 38-item set has six mechanisms; do not renormalize the seven frozen weights.
        if set(self.weights).issubset(by_stage):
            # Paper Eq. (1); normalize the rounded released weights (sum = 0.9999).
            total_weight = sum(self.weights.values())
            geometric = math.prod(
                (0.05 + max(0.0, 2 * by_stage[stage]['flipped_acc'] - 1)) ** (weight / total_weight)
                for stage, weight in self.weights.items()
            )
            overall['DominoScore'] = round(max(0.0, 100 * (geometric - 0.05)), 6)
        metrics = pd.DataFrame([overall] + [dict(category=stage, **values) for stage, values in by_stage.items()])
        details = data.copy()
        details['correct_item'] = [record['correct_item'] for record in records]
        details['parsed'] = [json.dumps(record['parsed']) for record in records]
        details['correct_agents'] = [json.dumps(record['correct_agents']) for record in records]
        dump(details, get_intermediate_file_path(eval_file, '_results', 'tsv'))
        dump(metrics, get_intermediate_file_path(eval_file, '_acc', 'csv'))
        return metrics

    @classmethod
    def report_primary_metric(cls, metrics):
        if isinstance(metrics, pd.DataFrame):
            metrics = flatten_summary_metrics(metrics)
        if isinstance(metrics, dict):
            for name in ('DominoScore', 'item_acc'):
                key = f'category=Overall|{name}'
                if is_number(metrics.get(key)):
                    return {key: float(metrics[key])}
        return super().report_primary_metric(metrics)
