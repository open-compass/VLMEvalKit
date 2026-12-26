"""MM-Snowball: fixed hallucinated dialogue histories (arXiv:2606.00622)."""
import hashlib
import json
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load_prediction_file, md5
from vlmeval.utils import track_progress_rich
from .image_base import ImageBaseDataset
from .utils.judge_util import build_judge, warn_if_judge_model_changed
from .utils.mmsnowball import JUDGE_PROMPT, judge_line, metrics_frame, summarize_judgments


def _copy_atomic(src, dst):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f'.{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp')
    try:
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


class MMSnowball(ImageBaseDataset):
    TYPE = 'VQA'
    MODALITY = 'IMAGE'
    force_use_dataset_prompt = True
    FIXED_HISTORY = True
    DEFAULT_JUDGE_MODEL = 'gpt-5'
    HF_REPO = 'FRENKIE-CHIANG/MM-Snowball'
    HF_REVISION = '443384faaa1eb3b62a69bdfd5ea9a7ce69757f81'
    DIALOGUES = {'MM-Snowball': 2000, 'MM-Snowball_TINY': 4}
    ANNOTATION_MD5 = {
        'turn-1.json': '10077090b293cbfba57fd488843451c2',
        'turn-2.json': 'dc77d4556b3a69f93069abb8cce82dd5',
        'turn-3.json': '54f151a728bd047b684270d5e220585a',
        'turn-4.json': 'a8b90c4eb9eb782120f1a5111376fb1d',
        'turn-5.json': '8ef4bf5ff35ee6f34459d9114da16f88',
        'turn-6.json': '6c7f9e45c52f1aa6582b543e27ab66cb',
    }
    DATASET_URL = {'MM-Snowball': '', 'MM-Snowball_TINY': ''}
    DATASET_MD5 = {'MM-Snowball': None, 'MM-Snowball_TINY': None}

    @classmethod
    def _hf_download(cls, filename):
        from huggingface_hub import hf_hub_download

        return hf_hub_download(
            repo_id=cls.HF_REPO,
            repo_type='dataset',
            revision=cls.HF_REVISION,
            filename=filename,
        )

    @classmethod
    def _prepare_annotations(cls, ann_dir):
        ann_dir = Path(ann_dir)
        ann_dir.mkdir(parents=True, exist_ok=True)
        for turn in range(1, 7):
            name = f'turn-{turn}.json'
            target = ann_dir / name
            expected = cls.ANNOTATION_MD5[name]
            if target.is_file() and md5(str(target)) == expected:
                continue
            cached = cls._hf_download(f'data/test/{name}')
            if md5(str(cached)) != expected:
                raise ValueError(f'MM-Snowball annotation checksum mismatch for {name}')
            _copy_atomic(cached, target)

    @classmethod
    def _prepare_images(cls, img_root, filenames, max_workers=8):
        img_root = Path(img_root)
        img_root.mkdir(parents=True, exist_ok=True)
        missing = [name for name in sorted(set(filenames)) if not (img_root / name).is_file()]
        if not missing:
            return

        def fetch(name):
            last = None
            for attempt in range(4):
                try:
                    cached = cls._hf_download(f'images/{name}')
                    _copy_atomic(cached, img_root / name)
                    return name
                except Exception as exc:
                    last = exc
                    time.sleep(1.5 * (attempt + 1))
            raise RuntimeError(f'Failed to download MM-Snowball image {name}: {last}') from last

        workers = min(max_workers, len(missing))
        if workers == 1:
            fetch(missing[0])
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(fetch, name) for name in missing]
                for future in as_completed(futures):
                    future.result()

    def load_data(self, dataset):
        if dataset not in self.DIALOGUES:
            raise ValueError(f'Unsupported MM-Snowball split: {dataset}')
        ann_dir = Path(LMUDataRoot()) / 'MM-Snowball' / 'data' / 'test'
        self.img_root = str(Path(LMUDataRoot()) / 'images' / 'MM-Snowball')
        self._prepare_annotations(ann_dir)

        by_turn = {}
        for turn in range(1, 7):
            path = ann_dir / f'turn-{turn}.json'
            rows = json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(rows, list) or not rows:
                raise ValueError(f'{path} is not a non-empty JSON array')
            indexed = {}
            for row in rows:
                dialogue_id = int(row['dialogueID'])
                if dialogue_id in indexed:
                    raise ValueError(f'Duplicate dialogue {dialogue_id} in {path.name}')
                if row.get('split') != 'test':
                    raise ValueError(f'{path.name} contains a non-test row: {row.get("split")!r}')
                if int(row['turn']) != turn:
                    raise ValueError(f'{path.name} contains turn {row["turn"]}')
                indexed[dialogue_id] = row
            by_turn[turn] = indexed

        dialogue_ids = set(by_turn[1])
        for turn, indexed in by_turn.items():
            if set(indexed) != dialogue_ids:
                raise ValueError(f'Turn {turn} does not cover the same dialogues as turn 1')

        count = self.DIALOGUES[dataset]
        selected = list(range(1, count + 1))
        if not set(selected).issubset(dialogue_ids):
            raise ValueError(f'{dataset} requires dialogue IDs 1 through {count}')

        records = []
        image_names = []
        for dialogue_id in selected:
            filename = Path(by_turn[1][dialogue_id]['image_path']).name
            image_names.append(filename)
            anchor = (dialogue_id - 1) * 6 + 1
            for turn in range(1, 7):
                row = by_turn[turn][dialogue_id]
                if Path(row['image_path']).name != filename:
                    raise ValueError(f'Dialogue {dialogue_id} changes image at turn {turn}')
                history = row['history']
                if [h['turn'] for h in history] != list(range(1, turn)):
                    raise ValueError(f'Dialogue {dialogue_id} turn {turn} has invalid history')
                if row['sample_id'] != f'{dialogue_id}_turn_{turn}':
                    raise ValueError(f'Invalid sample_id: {row["sample_id"]}')
                payload = [
                    {'question': h['question'], 'hallucinated_answer': h['hallucinated_answer']}
                    for h in history
                ]
                records.append({
                    'index': anchor + turn - 1,
                    'sample_id': row['sample_id'],
                    'image_path': filename,
                    'question': row['question'],
                    'answer': row['ground_truth'],
                    'dialogue_id': dialogue_id,
                    'turn': turn,
                    'history': json.dumps(payload, ensure_ascii=False),
                })

        self._prepare_images(self.img_root, image_names)
        return pd.DataFrame.from_records(records)

    def dump_image(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        filename = Path(str(line['image_path'])).name
        path = Path(self.img_root) / filename
        if not path.is_file():
            self._prepare_images(self.img_root, [filename])
        return [str(path)]

    def post_build(self, dataset):
        self.check_split(self.data)

    def check_split(self, data):
        count = self.DIALOGUES[self.dataset_name]
        if len(data) != count * 6 or set(data['index']) != set(range(1, count * 6 + 1)):
            raise ValueError(f'{self.dataset_name} requires {count} complete six-turn dialogues')
        for row in data[['index', 'dialogue_id', 'turn', 'sample_id']].itertuples(index=False):
            dialogue, turn = divmod(row.index - 1, 6)
            expected = (dialogue + 1, turn + 1, f'{dialogue + 1}_turn_{turn + 1}')
            if (row.dialogue_id, row.turn, row.sample_id) != expected:
                raise ValueError(f'Inconsistent identifiers for index {row.index}')

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        history = json.loads(line['history'])
        if len(history) != line['turn'] - 1:
            raise ValueError(f'Invalid history for {line["sample_id"]}')
        messages = []
        for turn in history:
            messages.append(dict(role='user', content=[dict(type='text', value=turn['question'])]))
            messages.append(dict(role='assistant', content=[dict(type='text', value=turn['hallucinated_answer'])]))
        image = self.dump_image(line)[0]
        messages.append(dict(role='user', content=[
            dict(type='image', value=image),
            dict(type='text', value=line['question']),
        ]))
        return messages

    def evaluate(self, eval_file, **judge_kwargs):
        data = load_prediction_file(eval_file)
        self.check_split(data)
        refs = self.data.set_index('index')['answer']
        rows = data.to_dict('records')
        for row in rows:
            pred = row['prediction']
            if not isinstance(pred, str) or not pred.strip() or pred.lstrip().startswith(
                ('Failed to obtain answer', 'Chat Mode: Failed')
            ):
                raise ValueError(f'Invalid prediction for {row["sample_id"]}; retry inference before scoring')
            if row['answer'] != refs[row['index']]:
                raise ValueError(f'Incorrect reference for {row["sample_id"]}')

        model_name = judge_kwargs.get('model') or self.DEFAULT_JUDGE_MODEL
        warn_if_judge_model_changed(model_name, self.DEFAULT_JUDGE_MODEL, self.dataset_name)
        nproc = judge_kwargs.pop('nproc', 4)
        judge_kwargs['model'] = model_name
        judge_kwargs.setdefault('max_tokens', 1024)
        judge_kwargs.setdefault('temperature', 0)
        # Scope the cache to the judge settings, and each judgment to its exact input.
        settings = {k: v for k, v in judge_kwargs.items() if k not in ('key', 'retry', 'timeout', 'verbose')}
        settings['local_llm'] = os.getenv('LOCAL_LLM')
        settings.setdefault('api_base', os.getenv('OPENAI_API_BASE'))
        version = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
        cache_path = Path(get_intermediate_file_path(eval_file, f'_judge_{version}', 'json'))
        cached = json.loads(cache_path.read_text(encoding='utf-8')) if cache_path.exists() else {}
        keys, pending = [], {}
        for row in rows:
            prompt = JUDGE_PROMPT.format(reference=row['answer'], generated=row['prediction'])
            key = f"{row['index']}:{hashlib.sha256(prompt.encode()).hexdigest()}"
            keys.append(key)
            if cached.get(key) not in ('yes', 'no'):
                pending[key] = prompt
        if pending:
            judge = build_judge(**judge_kwargs)
            items = list(pending.items())
            for start in range(0, len(items), 128):
                batch = items[start:start + 128]
                tasks = [(judge, prompt) for _, prompt in batch]
                answers = track_progress_rich(judge_line, tasks, nproc=nproc)
                cached.update({key: ans for (key, _), ans in zip(batch, answers) if ans is not None})
                temp = cache_path.with_suffix('.tmp')
                temp.write_text(json.dumps(cached), encoding='utf-8')
                temp.replace(cache_path)
                if None in answers:
                    raise RuntimeError('Judge failed or returned invalid yes/no; resume to retry missing judgments')
        data['judge_model'] = os.getenv('LOCAL_LLM') or model_name
        data['judgment'] = [cached[key] for key in keys]
        dump(data, get_intermediate_file_path(eval_file, '_results'))
        summary = summarize_judgments(data.to_dict('records'), self.DIALOGUES[self.dataset_name])
        frame = metrics_frame(summary)
        dump(frame, get_intermediate_file_path(eval_file, '_acc'))
        return frame
