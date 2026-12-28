"""IsoBench (COLM 2024), https://huggingface.co/datasets/isobench/IsoBench.

Multimodal reasoning benchmark with 1,887 visual problems across 10 tasks and 4 domains:
Science (``chemistry``, ``physics``), Math (``math_parity``, ``math_convexity``,
``math_breakpoint``), Algorithms (``graph_connectivity``, ``graph_maxflow``,
``graph_isomorphism``), and Games (``winner_id``, ``puzzle``). Prompts and deterministic
per-task / macro scoring follow the official COLM 2024 release
(https://github.com/IsoBench/IsoBench-Eval, arXiv:2404.01266, CC-BY-SA-4.0). No LLM judge needed.
"""

import ast
import io
import json
import os
import re
import string
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load
from vlmeval.smp.status_report import flatten_summary_metrics, is_number
from .image_base import ImageBaseDataset

ALPHABET = string.ascii_uppercase

DOMAINS = ('science', 'math', 'algorithm', 'game')
DOMAIN_TASKS = {
    'science': ('chemistry', 'physics'),
    'math': ('math_parity', 'math_convexity', 'math_breakpoint'),
    'algorithm': ('graph_connectivity', 'graph_maxflow', 'graph_isomorphism'),
    'game': ('winner_id', 'puzzle'),
}
ALL_TASKS = tuple(t for domain in DOMAINS for t in DOMAIN_TASKS[domain])
TASK_TO_DOMAIN = {task: domain for domain, tasks in DOMAIN_TASKS.items() for task in tasks}

TASK_ANSWER_TYPE = {
    'chemistry': 'mcq',
    'physics': 'mcq',
    'math_parity': 'parity',
    'math_convexity': 'convexity',
    'math_breakpoint': 'integer',
    'graph_connectivity': 'yes_no',
    'graph_maxflow': 'integer',
    'graph_isomorphism': 'yes_no',
    'winner_id': 'winner',
    'puzzle': 'chess_move',
}

NUMBER_WORDS = {
    'zero': '0',
    'one': '1',
    'two': '2',
    'three': '3',
    'four': '4',
    'five': '5',
    'six': '6',
    'seven': '7',
    'eight': '8',
    'nine': '9',
    'ten': '10',
    'eleven': '11',
    'twelve': '12',
    'thirteen': '13',
    'fourteen': '14',
    'fifteen': '15',
    'sixteen': '16',
    'seventeen': '17',
    'eighteen': '18',
    'nineteen': '19',
    'twenty': '20',
}

EXPLICIT_TAIL_RE = re.compile(
    r'(?:final\s+answer|the\s+correct\s+(?:answer|option)|answer|conclusion|verdict)\s*'
    r'(?:is|:|=)\s*([^\n]+)',
    re.IGNORECASE,
)
MCQ_EXPLICIT_PATTERNS = (
    re.compile(
        r'(?:final\s+answer|the\s+correct\s+(?:answer|option)|answer|option|choice)\s*'
        r'(?:is|:|=)\s*\(?([A-Za-z])\)?(?![A-Za-z])',
        re.IGNORECASE,
    ),
    re.compile(r'\*\*\s*\(?([A-Z])\)?\s*\*\*(?![A-Za-z])'),
)
PAREN_CHOICE_RE = re.compile(r'\(([A-Z])\)')
STANDALONE_UPPER_RE = re.compile(r'(?<![A-Za-z0-9])([A-Z])(?![A-Za-z0-9])')

NEITHER_PHRASE_RE = re.compile(
    r'\b(?:neither\s+(?:even|odd)|not\s+even\s+(?:and|or)\s+not\s+odd)\b',
    re.IGNORECASE,
)
PARITY_TOKEN_RE = re.compile(r'\b(even|odd|neither)\b', re.IGNORECASE)
CONVEXITY_NEG_RE = re.compile(r'\bnot\s+(convex|concave)\b', re.IGNORECASE)
CONVEXITY_TOKEN_RE = re.compile(r'\b(convex|concave)\b', re.IGNORECASE)
WINNER_TOKEN_RE = re.compile(r'\b(white|black|draw|tie|stalemate)\b', re.IGNORECASE)

YES_NO_TOKEN_RE = re.compile(
    r'\b('
    r'not\s+connected|not\s+isomorphic|non[\-\s]?isomorphic|disconnected|'
    r'no\s+path|are\s+not\s+(?:connected|isomorphic)|'
    r'false|no|'
    r'are\s+(?:connected|isomorphic)|true|yes|connected|isomorphic'
    r')\b',
    re.IGNORECASE,
)
INT_TOKEN_RE = re.compile(r'(?<![A-Za-z0-9\.\-])(-?\d{1,3}(?:,\d{3})+|-?\d+)(?:\.0+)?(?![\d\.])')
WORD_NUM_RE = re.compile(r'\b(' + '|'.join(NUMBER_WORDS) + r')\b', re.IGNORECASE)
UCI_MOVE_RE = re.compile(r'\b([a-h][1-8])\s*[-–x]?\s*([a-h][1-8])([qrbn])?\b', re.IGNORECASE)
LATEX_WRAPPER_RE = re.compile(r'\\(?:text|textbf|mathbf|mathrm|mathit)\{([^{}]*)\}')


def _strip_latex_wrappers(text):
    """Unwrap simple LaTeX formatting commands like ``\\text{even}``."""
    prev = None
    cur = text.strip()
    while prev != cur:
        prev = cur
        cur = LATEX_WRAPPER_RE.sub(r'\1', cur).strip()
    return cur.strip('$').strip()


def extract_boxed(text):
    """Return the content of the last ``\\boxed{...}`` expression (supporting nested braces)."""
    results = []
    idx = 0
    marker = '\\boxed{'
    while True:
        pos = text.find(marker, idx)
        if pos == -1:
            break
        start = pos + len(marker)
        depth = 1
        cur = start
        while cur < len(text) and depth > 0:
            if text[cur] == '{':
                depth += 1
            elif text[cur] == '}':
                depth -= 1
            cur += 1
        if depth == 0:
            results.append(_strip_latex_wrappers(text[start:cur - 1]))
            idx = cur
        else:
            break
    return results[-1] if results else ''


def parse_choices_field(choices_raw):
    """Parse IsoBench science ``choices`` string/list into an ordered ``{letter: text}`` dict."""
    if isinstance(choices_raw, (list, tuple)):
        items = [str(c).strip() for c in choices_raw]
    elif isinstance(choices_raw, str) and choices_raw.strip():
        try:
            parsed = ast.literal_eval(choices_raw)
            items = [str(c).strip() for c in parsed] if isinstance(parsed, (list, tuple)) else []
        except (ValueError, SyntaxError):
            items = []
    else:
        items = []
    return {ALPHABET[i]: item for i, item in enumerate(items) if i < len(ALPHABET)}


def normalize_ground_truth(task, raw_label):
    """Normalize a verified HF ``label`` value into canonical string form for ``task``."""
    ans_type = TASK_ANSWER_TYPE[task]
    if ans_type == 'mcq':
        if isinstance(raw_label, (int, float)) and not pd.isna(raw_label):
            return ALPHABET[int(raw_label)]
        text = str(raw_label).strip()
        if text.isdigit():
            return ALPHABET[int(text)]
        return text.upper()
    if ans_type == 'yes_no':
        if isinstance(raw_label, bool):
            return 'yes' if raw_label else 'no'
        low = str(raw_label).strip().lower()
        return 'yes' if low in ('true', 'yes', '1') else 'no'
    if ans_type == 'integer':
        return str(int(float(str(raw_label).strip())))
    if ans_type in ('parity', 'convexity', 'winner', 'chess_move'):
        return str(raw_label).strip().lower()
    return str(raw_label).strip().lower()


def _parse_mcq(text, options):
    valid = set(options.keys()) if options else set(ALPHABET[:6])
    cleaned = text.strip()
    if not cleaned:
        return ''
    if options:
        lowered_clean = cleaned.lower()
        exact = [k for k, v in options.items() if v and v.strip().lower() == lowered_clean]
        if len(exact) == 1:
            return exact[0]
    if len(cleaned) == 1 and cleaned.upper() in valid:
        return cleaned.upper()
    leading = re.match(r'^\s*\(([A-Za-z])\)', cleaned)
    if leading and leading.group(1).upper() in valid:
        return leading.group(1).upper()
    leading_punct = re.match(r'^\s*([A-Za-z])\s*[\.\):](?:\s|$)', cleaned)
    if leading_punct and leading_punct.group(1).upper() in valid:
        return leading_punct.group(1).upper()
    for pat in MCQ_EXPLICIT_PATTERNS:
        matches = [
            m.group(1).upper() for m in pat.finditer(cleaned) if m.group(1).upper() in valid
        ]
        if matches:
            return matches[-1]
    parens = [m.group(1) for m in PAREN_CHOICE_RE.finditer(cleaned) if m.group(1) in valid]
    if parens:
        return parens[-1]
    uppers = [m.group(1) for m in STANDALONE_UPPER_RE.finditer(cleaned) if m.group(1) in valid]
    if uppers:
        return uppers[-1]
    if options:
        lowered = cleaned.lower()
        matched = [k for k, v in options.items() if v and v.lower() in lowered]
        if len(matched) == 1:
            return matched[0]
    return ''


def _parse_parity(text):
    if NEITHER_PHRASE_RE.search(text):
        return 'neither'
    matches = [m.group(1).lower() for m in PARITY_TOKEN_RE.finditer(text)]
    return matches[-1] if matches else ''


def _parse_convexity(text):
    neg_matches = list(CONVEXITY_NEG_RE.finditer(text))
    tok_matches = list(CONVEXITY_TOKEN_RE.finditer(text))
    if not tok_matches:
        return ''
    last_tok = tok_matches[-1]
    for nm in neg_matches:
        if nm.end() == last_tok.end():
            return 'concave' if last_tok.group(1).lower() == 'convex' else 'convex'
    return last_tok.group(1).lower()


def _parse_winner(text):
    matches = [m.group(1).lower() for m in WINNER_TOKEN_RE.finditer(text)]
    if not matches:
        return ''
    token = matches[-1]
    return 'draw' if token in ('tie', 'stalemate') else token


def _parse_yes_no(text):
    matches = [m.group(1).lower() for m in YES_NO_TOKEN_RE.finditer(text)]
    if not matches:
        return ''
    last = matches[-1]
    if last in ('yes', 'true', 'connected', 'isomorphic') or last.startswith('are '):
        if 'not' in last:
            return 'no'
        return 'yes'
    return 'no'


def _parse_integer(text):
    ints = INT_TOKEN_RE.findall(text)
    if ints:
        return str(int(ints[-1].replace(',', '')))
    words = [m.group(1).lower() for m in WORD_NUM_RE.finditer(text)]
    if words:
        return NUMBER_WORDS[words[-1]]
    return ''


def _parse_chess_move(text):
    matches = UCI_MOVE_RE.findall(text)
    if not matches:
        return ''
    src, dst, promo = matches[-1]
    return f'{src}{dst}{promo}'.lower()


def _parse_span_by_type(span, ans_type, options=None):
    if ans_type == 'mcq':
        return _parse_mcq(span, options)
    if ans_type == 'parity':
        return _parse_parity(span)
    if ans_type == 'convexity':
        return _parse_convexity(span)
    if ans_type == 'winner':
        return _parse_winner(span)
    if ans_type == 'yes_no':
        return _parse_yes_no(span)
    if ans_type == 'integer':
        return _parse_integer(span)
    if ans_type == 'chess_move':
        return _parse_chess_move(span)
    return span.strip().lower()


def parse_prediction(response, task, options=None):
    """Deterministically extract canonical prediction for IsoBench ``task``."""
    if response is None or (not isinstance(response, str) and pd.isna(response)):
        return ''
    text = str(response).strip()
    if not text:
        return ''

    if '</think>' in text:
        tail = text.split('</think>')[-1].strip()
        if tail:
            text = tail

    ans_type = TASK_ANSWER_TYPE[task]

    # 1. \boxed{...} takes highest precedence (matches official IsoBench-Eval).
    boxed = extract_boxed(text)
    if boxed:
        parsed = _parse_span_by_type(boxed, ans_type, options)
        if parsed:
            return parsed

    # 2. Explicit final-answer phrases before scanning the full response.
    tail_matches = list(EXPLICIT_TAIL_RE.finditer(text))
    for match in reversed(tail_matches):
        parsed = _parse_span_by_type(match.group(1), ans_type, options)
        if parsed:
            return parsed

    # 3. Full response deterministic fallback.
    return _parse_span_by_type(text, ans_type, options)


def _save_image_entry(image_obj, path):
    """Persist a Hugging Face parquet image entry to ``path`` as an RGB PNG."""
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.stem}.{os.getpid()}.tmp{path.suffix}')
    if isinstance(image_obj, dict) and image_obj.get('bytes') is not None:
        with Image.open(io.BytesIO(image_obj['bytes'])) as img:
            img.convert('RGB').save(tmp, format='PNG')
    elif isinstance(image_obj, Image.Image):
        image_obj.convert('RGB').save(tmp, format='PNG')
    elif isinstance(image_obj, (bytes, bytearray)):
        with Image.open(io.BytesIO(image_obj)) as img:
            img.convert('RGB').save(tmp, format='PNG')
    else:
        raise TypeError(f'Unsupported image entry type: {type(image_obj)}')
    tmp.replace(path)


def build_task_prompt(row):
    """Build the visual evaluation prompt for a normalized IsoBench row."""
    task = row['task']
    if task in ('chemistry', 'physics'):
        options = json.loads(row['options_json'])
        opts_str = '\n'.join(f'({k}) {v}' for k, v in options.items())
        return (f"Question: {row['question']}\n"
                f'Options:\n{opts_str}\n'
                'Analyze the scientific figure and respond with the letter of the correct option '
                'inside \\boxed{} (for example, \\boxed{A}).')
    if task == 'math_parity':
        return (
            'Looking at the function plot, determine if the function is even, odd, or neither. '
            'Put your final answer (even, odd, or neither) inside \\boxed{}.')
    if task == 'math_convexity':
        domain = str(row.get('domain', '')).strip()
        domain_clause = (f' Restrict your analysis to the domain {domain}.'
                         if domain and domain.lower() not in ('none', 'nan') else '')
        return ('Looking at the function plot, determine if the function is convex or concave.'
                f'{domain_clause} '
                'Put your final answer (convex or concave) inside \\boxed{}.')
    if task == 'math_breakpoint':
        return ('Looking at the piecewise linear function plot, count the number of breakpoints '
                '(corners/vertices where the slope changes). '
                'Put your final integer answer inside \\boxed{}.')
    if task == 'graph_connectivity':
        return (
            f"Looking at the graph, determine if query nodes {row['query_node_1']} and "
            f"{row['query_node_2']} (colored {row['query_nodes_color']}) are connected by a path. "
            'Note: Node indexing starts from 0. '
            'Put your final answer (Yes or No) inside \\boxed{}.')
    if task == 'graph_maxflow':
        return (f"Looking at the flow network, determine the maximum flow from source node "
                f"{row['source_node']} (colored {row['source_node_color']}) to sink node "
                f"{row['sink_node']} (colored {row['sink_node_color']}). "
                'Note: Node indexing starts from 0. '
                'Put your final integer answer inside \\boxed{}.')
    if task == 'graph_isomorphism':
        return ('Looking at the two graphs, determine if they are isomorphic '
                '(structurally identical). '
                'Note: Node indexing starts from 0. '
                'Put your final answer (Yes or No) inside \\boxed{}.')
    if task == 'winner_id':
        return ('Looking at the chess board position, determine the winner of the game '
                '(White, Black, or Draw). '
                'Put your final answer (White, Black, or Draw) inside \\boxed{}.')
    if task == 'puzzle':
        return ('Looking at the chess puzzle board, predict the best first move in Algebraic '
                'Coordinate Notation (UCI format, e.g., d2d1, e5a1, c4f4). '
                'Put your final move inside \\boxed{}.')
    raise ValueError(f'Unknown IsoBench task: {task}')


class IsoBench(ImageBaseDataset):
    """IsoBench (COLM 2024) 1,887-question visual reasoning benchmark across 10 tasks."""

    TYPE = 'VQA'
    MODALITY = 'IMAGE'
    force_use_dataset_prompt = True
    PASS_K_HIT_COL = 'hit'
    PASS_K_DETAIL_FORMAT = 'tsv'
    REPO_ID = 'isobench/IsoBench'
    REVISION = 'd98362d74af6cd91c937b0c609ac49aaed788fb6'
    SPLITS = {
        'IsoBench': ALL_TASKS,
        'IsoBench_Science': DOMAIN_TASKS['science'],
        'IsoBench_Math': DOMAIN_TASKS['math'],
        'IsoBench_Algorithm': DOMAIN_TASKS['algorithm'],
        'IsoBench_Game': DOMAIN_TASKS['game'],
    }

    @classmethod
    def supported_datasets(cls):
        return list(cls.SPLITS)

    def _download_parquet(self, task):
        return hf_hub_download(
            repo_id=self.REPO_ID,
            filename=f'{task}/validation-00000-of-00001.parquet',
            repo_type='dataset',
            revision=self.REVISION,
        )

    def load_data(self, dataset):
        if dataset not in self.SPLITS:
            raise ValueError(f'Unknown IsoBench dataset: {dataset}')
        tasks = self.SPLITS[dataset]
        self.img_root = str(Path(LMUDataRoot()) / 'images' / 'IsoBench')

        rows = []
        idx = 0
        for task in tasks:
            domain = TASK_TO_DOMAIN[task]
            raw_df = pd.read_parquet(self._download_parquet(task))
            for local_idx, row in raw_df.iterrows():
                sample_id = str(row.get('id', f'{task}_{local_idx}')).strip()
                safe_id = re.sub(r'[^A-Za-z0-9_.-]+', '_', sample_id)
                img_name = f'{task}_{safe_id}.png'
                _save_image_entry(row['image'], Path(self.img_root) / img_name)

                options_map = (
                    parse_choices_field(row.get('choices')) if task in ('chemistry',
                                                                        'physics') else {})
                rows.append({
                    'index':
                    idx,
                    'sample_id':
                    sample_id,
                    'domain':
                    domain,
                    'task':
                    task,
                    'question':
                    str(row.get('question', '')).strip(),
                    'options_json':
                    json.dumps(options_map, ensure_ascii=False),
                    'answer':
                    normalize_ground_truth(task, row['label']),
                    'func_domain':
                    '' if pd.isna(row.get('domain', '')) else str(row.get('domain', '')),
                    'query_nodes_color':
                    str(row.get('query_nodes_color', '')).strip(),
                    'query_node_1':
                    '' if pd.isna(row.get('query_node_1', '')) else str(
                        row.get('query_node_1', '')),
                    'query_node_2':
                    '' if pd.isna(row.get('query_node_2', '')) else str(
                        row.get('query_node_2', '')),
                    'source_node':
                    '' if pd.isna(row.get('source_node', '')) else str(row.get('source_node', '')),
                    'source_node_color':
                    str(row.get('source_node_color', '')).strip(),
                    'sink_node':
                    '' if pd.isna(row.get('sink_node', '')) else str(row.get('sink_node', '')),
                    'sink_node_color':
                    str(row.get('sink_node_color', '')).strip(),
                    'image_path':
                    img_name,
                })
                idx += 1
        return pd.DataFrame(rows)

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        row_dict = dict(line)
        row_dict['domain'] = row_dict.get('func_domain', '')
        prompt = build_task_prompt(row_dict)
        return [
            dict(type='image', value=self.dump_image(line)[0]),
            dict(type='text', value=prompt),
        ]

    @staticmethod
    def _summarize(name, frame):
        n = len(frame)
        parsed = int((frame['parsed'] != '').sum())
        acc = 100.0 * float(frame['hit'].mean()) if n else float('nan')
        return {'Category': name, 'N': n, 'Parsed': parsed, 'Accuracy': round(acc, 4)}

    def evaluate(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        if 'prediction' not in data:
            raise ValueError('IsoBench predictions must include a prediction column')
        meta = self.data.set_index(self.data['index'].astype(str))

        parsed_list = []
        answers = []
        domains = []
        tasks = []
        for _, row in data.iterrows():
            item = meta.loc[str(row['index'])]
            task = str(item['task'])
            options_map = json.loads(item['options_json']) if item['options_json'] else None
            parsed_list.append(parse_prediction(row['prediction'], task, options_map))
            raw_ans = str(item['answer']).strip()
            answers.append(raw_ans.upper() if TASK_ANSWER_TYPE[task] == 'mcq' else raw_ans.lower())
            domains.append(str(item['domain']))
            tasks.append(task)

        details = data.copy().reset_index(drop=True)
        details['parsed'] = parsed_list
        details['answer'] = answers
        details['domain'] = domains
        details['task'] = tasks
        details['hit'] = details['parsed'] == details['answer']

        dump(details, get_intermediate_file_path(eval_file, '_results', self.PASS_K_DETAIL_FORMAT))

        summary_rows = [self._summarize('Overall', details)]

        task_accs = []
        task_rows = []
        for task in ALL_TASKS:
            sub = details[details['task'] == task]
            if len(sub):
                row_summary = self._summarize(f'task:{task}', sub)
                task_rows.append(row_summary)
                task_accs.append(row_summary['Accuracy'])

        if task_accs:
            macro_acc = sum(task_accs) / len(task_accs)
            summary_rows.append({
                'Category': 'Overall_Macro',
                'N': len(details),
                'Parsed': int((details['parsed'] != '').sum()),
                'Accuracy': round(macro_acc, 4),
            })

        for domain in DOMAINS:
            sub = details[details['domain'] == domain]
            if len(sub):
                summary_rows.append(self._summarize(f'domain:{domain}', sub))
        summary_rows.extend(task_rows)

        summary = pd.DataFrame(summary_rows)
        dump(summary, get_intermediate_file_path(eval_file, '_acc', 'csv'))
        return summary

    @classmethod
    def report_primary_metric(cls, metrics):
        if isinstance(metrics, pd.DataFrame):
            metrics = flatten_summary_metrics(metrics)
        key = 'Category=Overall|Accuracy'
        if isinstance(metrics, dict) and is_number(metrics.get(key)):
            return {key: float(metrics[key])}
        return super().report_primary_metric(metrics)
