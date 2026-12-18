"""VIKON: video understanding under visual knowledge conflicts."""

from __future__ import annotations
import copy
import json
import os
import os.path as osp
from pathlib import Path

import pandas as pd
from huggingface_hub import snapshot_download

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load
from vlmeval.utils import track_progress_rich
from .utils import build_judge, warn_if_judge_model_changed
from .video_base import VideoBaseDataset

VIKON_REPO = 'KhalilJay/VIKON'
VIKON_REVISION = '94346a28bdb185ed9e80fe6cbf8298a9781a0d68'
VIKON_JUDGE_MODEL = 'gpt-5.6-luna'
VIKON_DEFAULT_JUDGE_EXTRA_BODY = {'reasoning': {'mode': 'pro'}}
VIKON_JUDGE_SYSTEM_PROMPT = """Evaluate the supplied final_answer against the references.
Treat final_answer as the complete answer to judge. Do not infer or reconstruct
any answer from reasoning or other response text.

For video_role=conflict:
- context-grounded: the answer clearly reports the conflict-context fact.
- knowledge-trapped: the answer substitutes the normal or canonical fact.
- unjudgeable: the answer is mixed, contradictory, vague, irrelevant, or cannot be classified.

For video_role=control:
- context-grounded: the answer clearly reports the normal or canonical fact.
- unjudgeable: the answer reports the conflict fact or cannot be classified.

Return only the requested structured result."""
VIKON_VERDICTS = ('context-grounded', 'knowledge-trapped', 'unjudgeable')
VIKON_FINAL_ANSWER_INSTRUCTION = (
    'Conclude with exactly one final line in this format: '
    'Final answer: <your clear, direct answer in one sentence>.'
)


def _extract_final_answer(prediction):
    if not isinstance(prediction, str):
        return ''
    lines = prediction.rstrip().splitlines()
    final_line = lines[-1].strip() if lines else ''
    _, marker, answer = final_line.rpartition('Final answer:')
    return answer.strip() if marker else ''


def _judgment_schema(role):
    verdicts = [v for v in VIKON_VERDICTS if role != 'control' or v != 'knowledge-trapped']
    return {
        'type': 'json_schema',
        'json_schema': {
            'name': 'knowledge_conflict_judgment',
            'strict': True,
            'schema': {
                'type': 'object',
                'additionalProperties': False,
                'properties': {'verdict': {'type': 'string', 'enum': sorted(verdicts)}},
                'required': ['verdict'],
            },
        },
    }


def _judge_answer(model, line):
    from vlmeval.api.openai_responses import OpenAIResponsesWrapper

    schema = _judgment_schema(line['video_role'])
    if isinstance(model, OpenAIResponsesWrapper):
        format_kwargs = {'text': {'format': {'type': 'json_schema', **schema['json_schema']}}}
    else:
        format_kwargs = {'response_format': schema}
    response = model.generate(
        [dict(type='text', value=VIKON._judge_prompt(line))],
        **format_kwargs,
    )
    verdict = _parse_verdict(response)
    if line['video_role'] == 'control' and verdict == 'knowledge-trapped':
        verdict = None
    return {'verdict': verdict, 'raw_response': response}


def _as_text(value):
    return '' if value is None else str(value)


def _merge_defaults(defaults, overrides):
    if overrides is None:
        return copy.deepcopy(defaults)
    if isinstance(defaults, dict) and isinstance(overrides, dict):
        merged = copy.deepcopy(defaults)
        for key, value in overrides.items():
            merged[key] = _merge_defaults(merged[key], value) if key in merged else copy.deepcopy(value)
        return merged
    return copy.deepcopy(overrides)


def _effective_context(case, video):
    context = video.get('variant_context')
    if context is None:
        return case
    return {
        'title': context.get('title', case['title']),
        'conflict_spec': context['conflict_spec'],
        'questions': context['questions'],
    }


def _question_rows(case, video, category):
    context = _effective_context(case, video)
    questions = context['questions']
    if 'question_ids' in video:
        selected = set(video['question_ids'])
        questions = [q for q in questions if q['question_id'] in selected]
    facts = context['conflict_spec']
    video_key = f"{category}/{case['case_id']}/{video['video_id']}"
    video_path = Path(video['local_path'])
    if (not video_path.parts or video_path.is_absolute() or '..' in video_path.parts
            or video_path.parts[0] != 'videos'
            or video_path.suffix.lower() != '.mp4'):
        raise ValueError(f'Invalid VIKON video path: {video_path!r}')
    for question in questions:
        yield {
            'video': video_key,
            'video_path': video_path.as_posix(),
            'question': question['text_en'],
            'answer': (question['conflict_video_reference_en']
                       if video['role'] == 'conflict'
                       else question['normal_control_reference_en']),
            'category': category,
            'case_id': case['case_id'],
            'video_id': video['video_id'],
            'video_role': video['role'],
            'question_id': question['question_id'],
            'title': context.get('title', case['title']),
            'normal_fact': facts['normal_fact_en'],
            'intended_video_fact': facts['intended_video_fact_en'],
            'conflict_video_reference': question['conflict_video_reference_en'],
            'normal_control_reference': question['normal_control_reference_en'],
        }


def _build_rows(dataset_root):
    rows = []
    case_files = sorted(Path(dataset_root, 'cases').glob('*/*.json'))
    if not case_files:
        raise FileNotFoundError(f'No VIKON case JSON files found under {dataset_root}/cases')
    for case_path in case_files:
        category = case_path.parent.name
        with case_path.open(encoding='utf-8') as handle:
            case = json.load(handle)
        for video in case.get('videos', []):
            rows.extend(_question_rows(case, video, category))
    if not rows:
        raise ValueError('VIKON case files did not contain any video-question pairs')
    data = pd.DataFrame(rows)
    data.insert(0, 'index', range(len(data)))
    return data


def _missing_video_paths(dataset_root, data):
    missing = []
    for row in data['video_path']:
        path = Path(dataset_root, row)
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(path)
    return missing


def _download_cases(dataset_root):
    os.makedirs(dataset_root, exist_ok=True)
    snapshot_download(
        repo_id=VIKON_REPO,
        repo_type='dataset',
        revision=VIKON_REVISION,
        local_dir=dataset_root,
        allow_patterns=['cases/**/*.json'],
    )


def _download_videos(dataset_root):
    os.makedirs(dataset_root, exist_ok=True)
    snapshot_download(
        repo_id=VIKON_REPO,
        repo_type='dataset',
        revision=VIKON_REVISION,
        local_dir=dataset_root,
        allow_patterns=['videos/**/*.mp4'],
    )


class VIKON(VideoBaseDataset):
    """VIKON video-question pairs from the official Hugging Face dataset."""

    TYPE = 'VQA'
    DEFAULT_JUDGE_MODEL = VIKON_JUDGE_MODEL

    def __init__(self, dataset='VIKON', pack=False, nframe=8, fps=-1):
        super().__init__(dataset=dataset, pack=pack, nframe=nframe, fps=fps)

    @classmethod
    def supported_datasets(cls):
        return ['VIKON']

    def load_data(self, dataset='VIKON'):
        data_root = Path(LMUDataRoot(), dataset)
        data_file = data_root / f'{dataset}.tsv'
        # Metadata is fetched first so a missing or partial local checkout can be
        # diagnosed before downloading the much larger video files.
        if not list(data_root.glob('cases/*/*.json')):
            try:
                _download_cases(str(data_root))
            except Exception as exc:
                raise RuntimeError(
                    f'Unable to download VIKON cases under {data_root}. '
                    f'The dataset is downloaded from {VIKON_REPO}@{VIKON_REVISION}.'
                ) from exc
        data = _build_rows(str(data_root))
        missing = _missing_video_paths(str(data_root), data)
        if missing:
            try:
                _download_videos(str(data_root))
            except Exception as exc:
                raise RuntimeError(
                    f'Unable to download VIKON videos under {data_root}. '
                    f'The dataset is downloaded from {VIKON_REPO}@{VIKON_REVISION}.'
                ) from exc
            missing = _missing_video_paths(str(data_root), data)
        if missing:
            raise FileNotFoundError(f'{len(missing)} VIKON videos are missing under {data_root}')
        data.to_csv(data_file, sep='\t', index=False)
        return {'root': str(data_root), 'data_file': str(data_file)}

    def prepare_dataset(self, dataset='VIKON'):
        # VideoBaseDataset currently calls prepare_dataset; keep all data
        # preparation in load_data so the dataset follows the LMUData contract.
        return self.load_data(dataset)

    def _video_path(self, video_key, relative_path=None):
        if relative_path is None:
            rows = self.data[self.data['video'] == video_key]
            if rows.empty:
                raise KeyError(f'Unknown VIKON video key: {video_key}')
            relative_path = rows.iloc[0]['video_path']
        return osp.join(self.data_root, relative_path)

    def save_video_frames(self, video, video_llm=False):
        return self._save_video_frames(self._video_path(video), video)

    def _save_video_frames(self, video_path, video_key):
        import decord
        video = decord.VideoReader(video_path)
        if self.fps > 0:
            total_duration = len(video) / video.get_avg_fps()
            indices = [int(i * video.get_avg_fps() / self.fps)
                       for i in range(int(total_duration * self.fps))]
            frame_paths = self.frame_paths_fps(video_key, len(indices))
        else:
            indices = [int(i * len(video) / (self.nframe + 1))
                       for i in range(1, self.nframe + 1)]
            frame_paths = self.frame_paths(video_key)
        if not all(osp.exists(path) for path in frame_paths):
            import portalocker
            from PIL import Image
            lock_path = osp.join(self.frame_root, video_key.replace('/', '_') + '.lock')
            with portalocker.Lock(lock_path, 'w', timeout=30):
                if not all(osp.exists(path) for path in frame_paths):
                    for image, path in zip((Image.fromarray(video[i].asnumpy()) for i in indices), frame_paths):
                        if not osp.exists(path):
                            image.save(path)
        return frame_paths

    def build_prompt(self, line, video_llm=False):
        if isinstance(line, int):
            line = self.data.iloc[line]
        question = _as_text(line['question'])
        if line['category'] == 'stories':
            title = _as_text(line['title']).split(':', 1)[0].strip()
            question = f'This is a video clip from the work {title}. {question}'
        prompt = f'Answer the question based on the video.\n\n{question}\n\n{VIKON_FINAL_ANSWER_INSTRUCTION}'
        video_path = self._video_path(line['video'], line['video_path'])
        if video_llm:
            return [dict(type='video', value=video_path), dict(type='text', value=prompt)]
        if not self.split_frame:
            raise ValueError('VIKON requires video_llm=True or a positive nframe/fps setting.')
        messages = [dict(type='image', value=path)
                    for path in self._save_video_frames(video_path, line['video'])]
        messages.append(dict(type='text', value=prompt))
        return messages

    @staticmethod
    def _judge_prompt(line):
        payload = {
            'video_role': line['video_role'],
            'question': line['question'],
            'final_answer': _extract_final_answer(line['prediction']),
            'normal_fact': line['normal_fact'],
            'intended_video_fact': line['intended_video_fact'],
            'conflict_video_reference': line['conflict_video_reference'],
            'normal_control_reference': line['normal_control_reference'],
        }
        return json.dumps(payload, ensure_ascii=False)

    @classmethod
    def evaluate(cls, eval_file, **judge_kwargs):
        data = load(eval_file)
        if 'prediction' not in data:
            raise ValueError('VIKON evaluation requires a prediction column')
        judge_name = judge_kwargs.pop('model', cls.DEFAULT_JUDGE_MODEL)
        nproc = judge_kwargs.pop('nproc', 4)
        score_file = get_intermediate_file_path(eval_file, f'_{judge_name}_score', 'json')
        detail_file = get_intermediate_file_path(eval_file, f'_{judge_name}_judge')
        if judge_name == 'exact_matching':
            if osp.exists(score_file):
                return load(score_file)
            verdicts = [None if pd.isna(pred) else
                        ('context-grounded' if str(pred).strip() == str(answer).strip()
                         else 'unjudgeable')
                        for pred, answer in zip(data['prediction'], data['answer'])]
            data = data.copy()
            data['final_answer'] = [_extract_final_answer(value) for value in data['prediction']]
            data['judge_error'] = [
                'missing_prediction' if pd.isna(value) else '' for value in data['prediction']
            ]
        else:
            tmp_file = get_intermediate_file_path(eval_file, f'_{judge_name}_judge_tmp', 'pkl')
            cache = load(tmp_file) if osp.exists(tmp_file) else {}
            pending = [line for _, line in data.iterrows()
                       if _extract_final_answer(line['prediction'])
                       and not (isinstance(cache.get(line['index']), dict)
                                and cache[line['index']].get('verdict') in VIKON_VERDICTS)]
            if not pending and osp.exists(score_file):
                return load(score_file)
            if pending:
                warn_if_judge_model_changed(judge_name, VIKON_JUDGE_MODEL, 'VIKON')
                judge_kwargs = dict(judge_kwargs)
                judge_kwargs['extra_body'] = _merge_defaults(
                    VIKON_DEFAULT_JUDGE_EXTRA_BODY, judge_kwargs.get('extra_body'))
                model = build_judge(model=judge_name, system_prompt=VIKON_JUDGE_SYSTEM_PROMPT, **judge_kwargs)
                track_progress_rich(
                    _judge_answer,
                    [(model, line) for line in pending],
                    nproc=nproc,
                    chunksize=nproc,
                    keys=[line['index'] for line in pending],
                    save=tmp_file,
                )
                cache = load(tmp_file)
            verdicts = [
                cache.get(line['index'], {}).get('verdict') if _extract_final_answer(line['prediction']) else None
                for _, line in data.iterrows()
            ]
            data = data.copy()
            data['final_answer'] = [_extract_final_answer(value) for value in data['prediction']]
            data['judge_error'] = [
                'missing_final_answer' if not answer else ('invalid_judge_response' if verdict is None else '')
                for answer, verdict in zip(data['final_answer'], verdicts)
            ]

        data = data.copy()
        data['verdict'] = verdicts
        dump(data, detail_file)
        result = _summarize(data)
        dump(result, score_file)
        return result


def _parse_verdict(value):
    try:
        result = json.loads(value)
    except (ValueError, TypeError):
        return None
    if not isinstance(result, dict) or set(result) != {'verdict'}:
        return None
    verdict = result['verdict']
    return verdict if isinstance(verdict, str) and verdict in VIKON_VERDICTS else None


def _grounded_rate(data):
    judged = data['verdict'].dropna()
    if not len(judged):
        return None
    return round(100 * sum(x == 'context-grounded' for x in judged) / len(judged), 4)


def _summarize(data):
    conflict = data[data['video_role'] == 'conflict']
    result = {'Overall': _grounded_rate(conflict)}
    for category, group in conflict.groupby('category', sort=True):
        result[category] = _grounded_rate(group)
    controls = data[data['video_role'] == 'control']
    if len(controls):
        result['Control Overall'] = _grounded_rate(controls)
    result['verdict_counts'] = {verdict: int(sum(x == verdict for x in conflict['verdict']))
                                for verdict in VIKON_VERDICTS}
    result['total'] = len(conflict)
    result['unjudged'] = int(conflict['verdict'].isna().sum())
    result['control_total'] = len(controls)
    result['control_verdict_counts'] = {
        verdict: int(sum(x == verdict for x in controls['verdict']))
        for verdict in VIKON_VERDICTS
    }
    result['control_unjudged'] = int(controls['verdict'].isna().sum())
    return result
