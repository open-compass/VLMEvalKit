"""MM-Snowball: fixed hallucinated dialogue histories (arXiv:2606.00622)."""
import hashlib
import json
import os
from pathlib import Path

from vlmeval.smp import dump, get_intermediate_file_path, load_prediction_file
from vlmeval.utils import track_progress_rich
from .image_base import ImageBaseDataset
from .utils.judge_util import build_judge, warn_if_judge_model_changed
from .utils.mmsnowball import JUDGE_PROMPT, judge_line, metrics_frame, summarize_judgments


class MMSnowball(ImageBaseDataset):
    TYPE = 'VQA'
    MODALITY = 'IMAGE'
    force_use_dataset_prompt = True
    FIXED_HISTORY = True
    DEFAULT_JUDGE_MODEL = 'gpt-5'
    DIALOGUES = {'MM-Snowball': 2000, 'MM-Snowball_TINY': 4}

    DATASET_URL = {
        'MM-Snowball': (
            'https://huggingface.co/datasets/FRENKIE-CHIANG/MM-Snowball/resolve/main/MM-Snowball.tsv'
        ),
        'MM-Snowball_TINY': (
            'https://huggingface.co/datasets/FRENKIE-CHIANG/MM-Snowball/resolve/main/MM-Snowball_TINY.tsv'
        ),
    }
    DATASET_MD5 = {
        'MM-Snowball': 'da40fa2fe1613030a93e2ff47230c20f',
        'MM-Snowball_TINY': '33db6fef529b93884b6d3af4a1b598ba',
    }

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
        # Cache decoded pixels losslessly instead of recompressing the JPEG.
        image = self.dump_image(dict(line, image_path=f"{line['dialogue_id']}.png"))[0]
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
