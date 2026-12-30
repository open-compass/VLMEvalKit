"""TSRBench (vision modality), https://huggingface.co/datasets/umd-zhou-lab/TSRBench.

Time series are rendered as images, and prompts, plots and answer scoring follow the authors'
vision inference and evaluation code (https://github.com/tianyi-lab/TSRBench, Apache-2.0):
``inference/vision_gpt/vision_inference.py``, ``inference/vision_gpt/vision_inference_abductive.py``
and ``evaluation/evaluate.py``. No LLM judge is needed.
"""

import ast
import json
import os
from io import BytesIO
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load
from vlmeval.smp.status_report import flatten_summary_metrics, is_number
from .image_base import ImageBaseDataset

# (file in the HF release, dimension, task name used by the authors' evaluation script)
TASKS = [
    ('perception/perception.jsonl', 'Perception', 'perception'),
    ('reasoning/etiological_reasoning.jsonl', 'Reasoning', 'etiological_reasoning'),
    ('reasoning/causal_reasoning.jsonl', 'Reasoning', 'causal_reasoning'),
    ('reasoning/abductive_reasoning.jsonl', 'Reasoning', 'abductive_reasoning'),
    ('reasoning/temporal_relation_reasoning.jsonl', 'Reasoning', 'temporal_relation_reasoning'),
    ('reasoning/numerical_reasoning.jsonl', 'Reasoning', 'math_reasoning'),
    ('reasoning/deductive_reasoning.jsonl', 'Reasoning', 'deductive_reasoning'),
    ('reasoning/inductive_reasoning.jsonl', 'Reasoning', 'inductive_reasoning'),
    ('prediction/time_series_forecasting.jsonl', 'Prediction', 'time_series_forecasting'),
    ('prediction/event_prediction.jsonl', 'Prediction', 'event_forecast'),
    ('decision/qualitative_decision.jsonl', 'Decision', 'pattern_decision'),
    ('decision/quantitative_decision.jsonl', 'Decision', 'quantitative_decision'),
]
# Perception categories as spelled in the release, and the authors' short names.
PERCEPTION_SUBTASKS = {
    'Pattern Recognition': 'perception_PR',
    'Noise Understanding': 'perception_NU',
    'Anolmaly Detection': 'perception_AD',
    'Similarity Analysis': 'perception_ComA',
}

ABDUCTIVE_PROMPT = """You are an expert in basketball game analysis. Your task is to perform abductive reasoning.
    Given a sequence of past events, future events, and corresponding time series data from a game, determine the most plausible event that occurred in between to link them.

    --- CONTEXT ---
    {past_events}
    ... [A CRITICAL EVENT HAPPENED HERE] ...
    {future_events}
    The image shows the win probability time series for both teams over the course of events. The vertical line marks the critical moment.
    --- TASK ---
    {question}
    {choices}

    Based on the context, events, and time series data in the image, what is the most likely event that happened? Please respond with a JSON object containing and answer: {{"answer": "X"}}."""  # noqa: E501


def _mcq_prompt(question, choices, series_names):
    # Same string as ask_with_timeseries in vision_inference.py, including its spacing.
    choice_text = '\n'
    if isinstance(choices, dict):
        for key in sorted(choices.keys()):
            choice_text += f'{key}. {choices[key]}\n'
    elif isinstance(choices, list):
        labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G']
        choice_text = ''.join(f'{labels[i]}. {val}\n' for i, val in enumerate(choices))
    if series_names:
        question = 'The time series in the image correspond to: ' + ', '.join(series_names) + '.\n\n' + question
    instruction = '\nOutput your reasoning and answer in JSON format.'
    return question + '\n\nSelect from the options below:' + choice_text + instruction


def _abductive_prompt(sample):
    context = sample['context']
    past = 'Past Events (History):\n'
    for time, event in zip(context['history_times'], context['history_events']):
        past += f'- {time}: {event}\n'
    future = 'Future Events:\n'
    for time, event in zip(context['future_times'], context['future_events']):
        future += f'- {time}: {event}\n'
    mcq = sample['multiple_choice_question']
    choices = '\nOptions:\n'
    for label, choice in zip(['A', 'B', 'C', 'D', 'E', 'F'], mcq['choices']):
        choices += f'{label}. {choice}\n'
    return ABDUCTIVE_PROMPT.format(past_events=past.strip(), future_events=future.strip(),
                                   question=mcq['question'], choices=choices.strip())


def _render_series(timeseries, series_names, task):
    """generate_image_from_timeseries in vision_inference.py."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    if series_names is None:
        series_names = [f'series_{i}' for i in range(len(timeseries))]
    filtered_ts, filtered_names = [], []
    for i, ts in enumerate(timeseries):
        name = series_names[i] if i < len(series_names) else ''
        name_lower = name.strip().lower() if isinstance(name, str) else ''
        if 'temporal' in task and name_lower == 'time stamps':
            continue
        if 'etiological' in task and name_lower == 'time':
            continue
        filtered_ts.append(ts)
        filtered_names.append(name)
    if len(filtered_ts) == 0:
        filtered_ts, filtered_names = list(timeseries), list(series_names)

    if len(filtered_ts) == 1:
        fig, ax = plt.subplots(figsize=(5, 2))
        ax.plot(filtered_ts[0], linewidth=2, color='blue')
        ax.grid(True)
        if filtered_names:
            ax.set_title(filtered_names[0], fontsize=10, fontweight='bold')
        ax.set_xlabel('Time / Index')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    else:
        fig, ax = plt.subplots(len(filtered_ts), 1, figsize=(6, len(filtered_ts) * 1.3))
        if not isinstance(ax, np.ndarray):
            ax = np.array([ax])
        for i in range(len(filtered_ts)):
            ax[i].plot(filtered_ts[i])
            ax[i].grid(True, alpha=0.3)
            if filtered_names and i < len(filtered_names):
                ax[i].set_ylabel(filtered_names[i], fontsize=9, fontweight='bold')
            ax[i].set_xlabel('Time / Index')
            ax[i].spines['top'].set_visible(False)
            ax[i].spines['right'].set_visible(False)
    buf = BytesIO()
    fig.savefig(buf, format='JPEG', dpi=100, bbox_inches='tight')
    plt.close(fig)
    return buf.getvalue()


def _render_abductive(sample):
    """generate_basketball_visualization in vision_inference_abductive.py."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ts_data = sample['numerical_time_series']
    a_hist, a_fut = ts_data['wp_Team A']['history'], ts_data['wp_Team A']['future']
    b_hist, b_fut = ts_data['wp_Team B']['history'], ts_data['wp_Team B']['future']
    critical_idx = len(a_hist)
    total_points = len(a_hist + a_fut)
    x_axis = list(range(total_points))

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(x_axis[:critical_idx], a_hist, 'b-', linewidth=2, label='Team A Win Prob (History)', alpha=0.8)
    ax.plot(x_axis[critical_idx:], a_fut, 'b--', linewidth=2, label='Team A Win Prob (Future)', alpha=0.8)
    ax.plot(x_axis[:critical_idx], b_hist, 'r-', linewidth=2, label='Team B Win Prob (History)', alpha=0.8)
    ax.plot(x_axis[critical_idx:], b_fut, 'r--', linewidth=2, label='Team B Win Prob (Future)', alpha=0.8)
    ax.axvline(x=critical_idx, color='green', linestyle='--', linewidth=2, alpha=0.7, label='Critical Moment')
    ax.set_xlim(0, total_points)
    ax.set_ylim(0, 1)
    ax.set_xlabel('Event Index', fontsize=11)
    ax.set_ylabel('Win Probability', fontsize=11)
    ax.set_title('Win Probability Evolution', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    buf = BytesIO()
    plt.savefig(buf, format='JPEG', dpi=100, bbox_inches='tight')
    plt.close()
    return buf.getvalue()


def _official_score(label, response):
    """evaluate_MCQ in evaluation/evaluate.py: 1.0 / 0.0, or None if the reply has no answer."""
    try:
        generated = ast.literal_eval(response)
    except Exception:
        return None
    if not isinstance(generated, dict) or 'answer' not in generated:
        return None
    answer = generated['answer']
    if not isinstance(answer, str):
        return None
    for ch in [',', '$', ' ', '*', '(', ')']:
        answer = answer.replace(ch, '')
    answer = answer.strip()
    if len(answer) == 0:
        return 0.0
    return 1.0 if answer[0].lower() == str(label).lower() else 0.0


def _balanced_brace_end(text, start):
    depth = 0
    quote = None
    escaped = False
    idx = start
    n = len(text)
    while idx < n:
        ch = text[idx]
        if quote is not None:
            if escaped:
                escaped = False
                idx += 1
            elif ch == '\\':
                escaped = True
                idx += 1
            elif text.startswith(quote, idx):
                idx += len(quote)
                quote = None
            else:
                idx += 1
            continue
        if ch in ('"', "'"):
            quote = ch * 3 if text.startswith(ch * 3, idx) else ch
            idx += len(quote)
            continue
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                return idx + 1
        idx += 1
    return None


def _extract_reply(prediction):
    """Find the JSON answer object in a free-form reply (models without structured output may
    wrap it in a code fence or add text around it). Returns a string for _official_score."""
    text = '' if pd.isna(prediction) else str(prediction).strip()
    decoder = json.JSONDecoder()
    matched = None
    idx = 0
    while True:
        start = text.find('{', idx)
        if start == -1:
            break
        obj = None
        end = None
        try:
            obj, end = decoder.raw_decode(text, start)
        except Exception:
            span_end = _balanced_brace_end(text, start)
            if span_end is not None:
                try:
                    obj = ast.literal_eval(text[start:span_end])
                    end = span_end
                except Exception:
                    pass
        if isinstance(obj, dict) and 'answer' in obj:
            matched = obj
            idx = end
        else:
            idx = start + 1
    if matched is not None:
        return repr({'answer': matched['answer']}) if isinstance(matched['answer'], str) else ''
    return text


class TSRBench(ImageBaseDataset):
    """4,125 multiple-choice questions on time series perception, reasoning, prediction and
    decision-making. Each question shows its series as a plot (vision modality of the paper)."""

    TYPE = 'MCQ'
    MODALITY = 'IMAGE'
    # Keep the authors' prompt instead of a model's own multiple-choice template.
    force_use_dataset_prompt = True
    PASS_K_HIT_COL = 'hit'
    REPO_ID = 'umd-zhou-lab/TSRBench'
    REVISION = '96243abcbeea227cc166c3e3c73738cbadd4e559'
    N_QUESTIONS = 4125
    DATASET_URL = {'TSRBench': ''}
    DATASET_MD5 = {'TSRBench': None}

    @classmethod
    def supported_datasets(cls):
        return ['TSRBench']

    def load_data(self, dataset):
        self.img_root = str(Path(LMUDataRoot()) / 'images' / 'TSRBench')
        self.samples = {}
        rows = []
        for filename, dimension, task in TASKS:
            path = hf_hub_download(self.REPO_ID, filename, repo_type='dataset', revision=self.REVISION)
            with open(path, encoding='utf-8') as f:
                samples = [json.loads(line) for line in f if line.strip()]
            for task_idx, sample in enumerate(samples):
                index = len(rows)
                if task == 'abductive_reasoning':
                    question = _abductive_prompt(sample)
                    answer = sample['multiple_choice_question']['answer']
                    category = task
                else:
                    question = _mcq_prompt(sample['question'], sample.get('choices', []),
                                           sample.get('name_of_series', None))
                    answer = sample['answer']
                    category = PERCEPTION_SUBTASKS[sample['category']] if task == 'perception' else task
                rows.append({
                    'index': index, 'question': question, 'answer': answer, 'category': category,
                    'l2-category': dimension, 'task': task, 'task_idx': task_idx,
                    'image_path': f'{index}.jpg',
                })
                self.samples[f'{index}.jpg'] = (task, sample)
        if len(rows) != self.N_QUESTIONS:
            raise ValueError(f'TSRBench: expected {self.N_QUESTIONS} questions, found {len(rows)}')
        return pd.DataFrame(rows)

    def dump_image(self, line):
        path = Path(self.img_root) / line['image_path']
        if not path.is_file():
            # Look up by image name: repeated runs rewrite the index.
            task, sample = self.samples[line['image_path']]
            if task == 'abductive_reasoning':
                image = _render_abductive(sample)
            else:
                image = _render_series(sample['timeseries'], sample.get('name_of_series', None), task)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f'{path.stem}.{os.getpid()}.tmp')
            tmp.write_bytes(image)
            tmp.replace(path)
        return [str(path)]

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        # The authors send the text before the image.
        return [dict(type='text', value=line['question']), dict(type='image', value=self.dump_image(line)[0])]

    @staticmethod
    def _accuracy(scores):
        return 100 * sum(scores) / len(scores) if scores else None

    def evaluate(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        data['score'] = [
            _official_score(answer, _extract_reply(prediction))
            for answer, prediction in zip(data['answer'], data['prediction'])
        ]
        data['hit'] = data['score'] == 1.0
        dump(data, get_intermediate_file_path(eval_file, '_results'))

        # Replies without an answer count as wrong here. The authors' script skips them, so
        # 'Overall (official)' reports that number too.
        rows = []
        groups = [('Overall', data)]
        dimensions = ['Perception', 'Reasoning', 'Prediction', 'Decision']
        groups += [(name, data[data['l2-category'] == name]) for name in dimensions]
        groups += [(name, data[data['category'] == name]) for name in PERCEPTION_SUBTASKS.values()]
        groups += [(task, data[data['task'] == task]) for _, _, task in TASKS[1:]]
        for name, group in groups:
            answered = group['score'].dropna()
            rows.append({
                'Category': name, 'N': len(group), 'Answered': len(answered),
                'Accuracy': self._accuracy(group['score'].fillna(0.0).tolist()),
                'Accuracy (official)': self._accuracy(answered.tolist()),
            })
        result = pd.DataFrame(rows)
        dump(result, get_intermediate_file_path(eval_file, '_acc', 'csv'))
        return result

    @classmethod
    def report_primary_metric(cls, metrics):
        if isinstance(metrics, pd.DataFrame):
            metrics = flatten_summary_metrics(metrics)
        key = 'Category=Overall|Accuracy'
        if isinstance(metrics, dict) and is_number(metrics.get(key)):
            return {key: float(metrics[key])}
        return super().report_primary_metric(metrics)
