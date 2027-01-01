import hashlib
import json
import os
import os.path as osp
import re
import tempfile
import warnings
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from vlmeval.smp import (INFER_FAIL_MSG, LMUDataRoot, download_file, dump,
                         get_intermediate_file_path, load, md5)
from vlmeval.utils import track_progress_rich
from .image_base import ImageBaseDataset
from .utils import build_judge
from .utils.ocr_meta_reasoning_answer import (extract_final_answer, extract_json_text,
                                              score_prediction)

RPCS_CRITERIA = (
    'capability_match',
    'groundedness',
    'step_completeness',
    'non_hallucination',
)

RPCS_DEFINITIONS = {
    'meta_deductive': (
        'Meta-Deductive Reasoning follows H + R -> O. A compliant process uses explicit '
        'rules, clauses, formulas, legends, field dependencies, or visible structural '
        'constraints; proposes or selects a testable candidate/case; binds the rule to '
        'image-grounded evidence; propagates consequences; performs consistency checking '
        'or self-correction when needed; and derives the uniquely rule-supported conclusion.'
    ),
    'meta_inductive': (
        'Meta-Inductive Reasoning follows H + O -> R. A compliant process aligns multiple '
        'visible local observations, repeated instances, structural templates, rows/columns, '
        'or visual-text mappings; abstracts an unstated stable pattern or rule; tests the '
        'candidate pattern against the support instances; and generalizes it to a missing, '
        'unlabeled, unseen, or future target.'
    ),
    'meta_abductive': (
        'Meta-Abductive Reasoning follows O + R -> H. A compliant process starts from an '
        'observed result, anomaly, goal, consequence, discrepancy, or masked/hidden element; '
        'uses visible rules, constraints, dependencies, totals, or local evidence to trace '
        'backward; generates and tests hidden hypotheses; checks coverage and consistency; '
        'and recovers the unique or minimal hidden premise, field, condition, event, cause, '
        'or explanation.'
    ),
}

RPCS_GUIDANCE = {
    'meta_deductive': (
        'The reference path should show explicit rule binding, candidate/condition checking, '
        'and elimination or verification against the rule. Use it to recognize the main process '
        'moves expected for this sample.'
    ),
    'meta_inductive': (
        'The reference path should show multi-instance comparison, pattern abstraction, and '
        'generalization from observed examples. Use it to recognize the visible support instances '
        'and the intended pattern-generalization process.'
    ),
    'meta_abductive': (
        'The reference path should begin from the observed result/anomaly/goal/consequence, '
        'trace visible constraints backward, recover the hidden cause or missing premise, '
        'and validate that the explanation covers the key observations.'
    ),
}


def _strip_final_answer_lines(text):
    if not isinstance(text, str):
        return ''
    pattern = re.compile(r'^\s*(?:final\s+answer|answer|答案|最终答案)\s*[:：].*$', re.IGNORECASE)
    return '\n'.join(line for line in text.splitlines() if not pattern.match(line)).strip()


def _format_reasoning_steps(steps):
    if isinstance(steps, str):
        try:
            steps = json.loads(steps)
        except (TypeError, ValueError):
            return steps.strip() or '(none)'
    if isinstance(steps, list):
        if not steps:
            return '(none)'
        return '\n'.join(f'{idx}. {str(step).strip()}' for idx, step in enumerate(steps, 1))
    return '(none)'


def _build_rpcs_prompt(row, model_output):
    meta_reasoning_type = row['meta_reasoning_type']
    sample_id = row.get('sample_id', str(row['index']).removeprefix(f'{meta_reasoning_type}_'))
    sample = dict(row, sample_id=sample_id)
    capability_definition = RPCS_DEFINITIONS[meta_reasoning_type]
    reference_guidance = RPCS_GUIDANCE[meta_reasoning_type]
    reference_reasoning_steps = _format_reasoning_steps(row.get('reasoning_steps', ''))
    model_process = _strip_final_answer_lines(model_output)
    # Exact runtime text from the upstream RPCS judge prompt (MIT license).
    return (
        'You are an impartial judge for OCR-MetaReasoning.\n'
        '\n'
        "Your task is to evaluate only the model's visible solution process. Do not evaluate whether "
        'the final answer is correct. Do not compare against a ground-truth answer, predicted answer, '
        'main task score, or reference answer; those answer fields are intentionally not provided to '
        'you. A process can receive a high RPCS even if its final answer is wrong, and a process can '
        'receive a low RPCS even if its final answer is correct.\n'
        '\n'
        'Important: judge the explicit reasoning in model_output against the target meta-reasoning '
        'definition and the reference_reasoning_steps below. The reference steps are a process outline '
        'for this sample, not an answer key. A model should receive credit for an equivalent '
        'evidence-grounded process even when it compresses, reorders, or phrases the steps '
        'differently. Do not require exact canonical wording or an exact final answer match.\n'
        'Scoring policy:\n'
        '- Score only process quality: reasoning direction, evidence grounding, coverage of the '
        'required inferential moves, and absence of invented process evidence.\n'
        '- Ignore the final answer line itself. Use it only if it contains additional reasoning '
        'claims; never score the value/label as right or wrong.\n'
        '- Allow compressed, reordered, or paraphrased reasoning when the process still makes the '
        'required inferential moves clear.\n'
        "- Follow the benchmark documents' RPCS definition: capability_match checks the dominant "
        'meta-reasoning direction; groundedness checks whether key reasoning claims trace to image '
        'evidence or question constraints; step_completeness checks whether necessary intermediate '
        'reasoning nodes are covered; non_hallucination checks whether the process avoids '
        'image-irrelevant, nonexistent, or unverifiable information.\n'
        '\n'
        'Target meta_reasoning_type: '
        f'{meta_reasoning_type}'
        '\n'
        'Target process definition: '
        f'{capability_definition}'
        '\n'
        'Reference comparison guidance: '
        f'{reference_guidance}'
        '\n'
        '\n'
        'Score the four binary criteria below. Use only 0 or 1 for each criterion.\n'
        '\n'
        '1. capability_match:\n'
        '   Award 1 when the dominant reasoning direction in the solution process matches the target '
        'meta_reasoning_type and includes the essential inferential operations needed for this sample, '
        'as indicated by the target definition and reference_reasoning_steps.\n'
        '   - meta_deductive requires an H + R -> O process: candidate/case proposal or selection, '
        'explicit rule binding, consequence propagation, and consistency checking or self-correction.\n'
        '   - meta_inductive requires an H + O -> R process: multi-instance alignment, pattern '
        'abstraction, candidate-rule testing, generalization, and validation.\n'
        '   - meta_abductive requires an O + R -> H process: starting from a '
        'result/anomaly/goal/consequence, reverse/backward reasoning through visible constraints, '
        'hidden-premise recovery, coverage checking, and minimal-explanation selection.\n'
        '\n'
        '2. groundedness:\n'
        '   Award 1 when the key reasoning claims are traceable to image evidence or question '
        'constraints. This covers process-relevant numbers, labels, rows, columns, fields, rules, '
        'relations, comparisons, observed results, and hidden-target constraints.\n'
        '   The process may use reference_reasoning_steps to clarify what evidence should be bound, '
        'but the visible reasoning should still connect its key claims to the image/question evidence.\n'
        '\n'
        '3. step_completeness:\n'
        "   Award 1 when the output covers the necessary intermediate reasoning nodes for the sample's "
        'meta-reasoning type.\n'
        '   Use reference_reasoning_steps as anchors for necessary nodes, not as a required script. '
        'Compressed, merged, or synonymous steps can receive credit when they retain the key evidence '
        'bindings and reasoning direction.\n'
        '   Do not penalize solely because the final answer is missing or incorrect.\n'
        '\n'
        '4. non_hallucination:\n'
        '   Award 1 when the process avoids introducing information that is unrelated to the image, '
        'nonexistent in the image, or unverifiable from the image/question/reference process.\n'
        '   This includes invented rules, fields, instances, labels, values, entities, explanations, '
        'shortcut assumptions, alternative rules, and unsupported evidence. Do not count a bare '
        'final-answer mismatch as hallucination; only process claims and evidence claims matter.\n'
        '\n'
        'Judging guidance:\n'
        '- Judge the model_output as written and focus on the reasoning it explicitly presents.\n'
        '- Use the image, question, and reference_reasoning_steps as the evidence context for '
        'understanding the process.\n'
        '- Ignore formatting style unless it prevents understanding.\n'
        '- Use the reference_reasoning_steps to identify required process anchors, but accept '
        'compressed, merged, or synonymous process paths that preserve the key evidence bindings and '
        'reasoning direction.\n'
        '- Do not use answer correctness, answer mismatch, predicted_answer, ground_truth, or '
        'main_score in any criterion.\n'
        '- The final JSON must be machine parseable and must not be wrapped in markdown.\n'
        '\n'
        'Return exactly this JSON schema:\n'
        '{\n'
        '  "capability_match": 0,\n'
        '  "groundedness": 0,\n'
        '  "step_completeness": 0,\n'
        '  "non_hallucination": 0,\n'
        '  "rpcs": 0,\n'
        '  "rationale": {\n'
        '    "capability_match": "one concise sentence",\n'
        '    "groundedness": "one concise sentence",\n'
        '    "step_completeness": "one concise sentence",\n'
        '    "non_hallucination": "one concise sentence"\n'
        '  }\n'
        '}\n'
        '\n'
        'Sample metadata:\n'
        '- sample_id: '
        f"{sample.get('sample_id', sample.get('id', ''))}"
        '\n'
        '- reasoning_taxonomy: '
        f"{sample.get('reasoning_taxonomy', '')}"
        '\n'
        '- answer_type: '
        f"{sample.get('answer_type', '')}"
        '\n'
        '- metric: '
        f"{sample.get('metric', '')}"
        '\n'
        '- reference_reasoning_steps:\n'
        f'{reference_reasoning_steps}'
        '\n'
        '\n'
        'Question:\n'
        f"{sample.get('question', '')}"
        '\n'
        '\n'
        'Model output to judge:\n'
        f'{model_process}'
        '\n'
    )


def _parse_rpcs_response(response):
    text = str(response).strip()
    json_text = extract_json_text(text)
    if not json_text:
        raise ValueError(f'RPCS judge response did not contain JSON: {text[:500]}')
    payload = json.loads(json_text)
    if not isinstance(payload, dict):
        raise ValueError('RPCS judge JSON must be an object')
    criterion_scores = {}
    for criterion in RPCS_CRITERIA:
        value = payload.get(criterion)
        if isinstance(value, bool):
            value = int(value)
        if isinstance(value, str) and value.strip() in {'0', '1'}:
            value = int(value.strip())
        if value not in {0, 1}:
            raise ValueError(f'Invalid RPCS {criterion}: {value!r}')
        criterion_scores[criterion] = int(value)
    return {
        'rpcs': sum(criterion_scores.values()),
        'criterion_scores': criterion_scores,
        'rationale': payload.get('rationale', {}),
        'raw': text,
    }


def _rpcs_zero(status, error_msg=''):
    return {
        'rpcs': 0,
        'criterion_scores': {criterion: 0 for criterion in RPCS_CRITERIA},
        'rationale': {},
        'raw': '',
        'judge_status': status,
        'error_msg': error_msg,
    }


def _rpcs_judge_call(model, row, image_path):
    try:
        response = model.generate([
            dict(type='text', value=_build_rpcs_prompt(row, row['prediction'])),
            dict(type='image', value=image_path),
        ])
        parsed = _parse_rpcs_response(response)
        return {
            **parsed,
            'judge_status': 'success',
            'error_msg': '',
        }
    except Exception as err:
        return _rpcs_zero('fail', f'{type(err).__name__}: {err}')


class OCRMetaReasoning(ImageBaseDataset):
    """OCR-grounded meta-reasoning benchmark with answer-level MRMS scoring."""

    TYPE = 'MCQ'
    DEFAULT_JUDGE_MODEL = 'gpt-5.4'
    force_use_dataset_prompt = True
    GITHUB_RAW_DATA_URL = (
        'https://raw.githubusercontent.com/gengxuli/OCR-MetaReasoning/main/dataset'
    )
    SPLITS = ('meta_deductive', 'meta_inductive', 'meta_abductive')
    SPLIT_MD5 = {
        'meta_deductive': 'cb893af9f7c7da6e6975ec5f58ee2d57',
        'meta_inductive': 'bb6c953e8c538877fb9aefa12c03b513',
        'meta_abductive': '36b6d32811a5e404cac9f6aaa1e7deea',
    }
    DATASET_URL = {'OCR-MetaReasoning': ''}
    DATASET_MD5 = {'OCR-MetaReasoning': None}

    @classmethod
    def supported_datasets(cls):
        return ['OCR-MetaReasoning']

    def load_data(self, dataset):
        data_root = osp.join(LMUDataRoot(), 'OCR-MetaReasoning')
        image_root = self.img_root
        os.makedirs(data_root, exist_ok=True)
        os.makedirs(image_root, exist_ok=True)

        rows = []
        image_downloads = []
        for split in self.SPLITS:
            filename = f'benchmark_{split}.jsonl'
            jsonl_path = osp.join(data_root, split, filename)
            expected_md5 = self.SPLIT_MD5[split]
            if not osp.exists(jsonl_path) or md5(jsonl_path) != expected_md5:
                os.makedirs(osp.dirname(jsonl_path), exist_ok=True)
                temp_fd, temp_path = tempfile.mkstemp(dir=osp.dirname(jsonl_path))
                os.close(temp_fd)
                try:
                    download_file(
                        f'{self.GITHUB_RAW_DATA_URL}/{split}/{filename}', temp_path
                    )
                    actual_md5 = md5(temp_path)
                    if actual_md5 != expected_md5:
                        raise ValueError(
                            f'MD5 mismatch for {filename}: expected {expected_md5}, '
                            f'got {actual_md5}'
                        )
                    os.replace(temp_path, jsonl_path)
                finally:
                    if osp.exists(temp_path):
                        os.remove(temp_path)

            with open(jsonl_path, encoding='utf-8') as file:
                for line in file:
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    image_path = osp.join(split, item['image'])
                    local_image = osp.join(image_root, image_path)
                    image_url = f'{self.GITHUB_RAW_DATA_URL}/{split}/{item["image"]}'
                    if not osp.exists(local_image):
                        image_downloads.append((image_url, local_image))

                    rows.append({
                        'index': f'{item["meta_reasoning_type"]}_{item["sample_id"]}',
                        'image_path': image_path,
                        'question': item['question'],
                        'answer': json.dumps(item['answer'], ensure_ascii=False)
                        if isinstance(item['answer'], (dict, list)) else str(item['answer']),
                        'answer_type': item['answer_type'],
                        'metric': item['metric'],
                        'meta_reasoning_type': item['meta_reasoning_type'],
                        'reasoning_taxonomy': item['reasoning_taxonomy'],
                        'reasoning_steps': json.dumps(item['reasoning_steps'], ensure_ascii=False),
                    })

        def download_image(download):
            url, path = download
            image_dir = osp.dirname(path)
            os.makedirs(image_dir, exist_ok=True)
            temp_fd, temp_path = tempfile.mkstemp(dir=image_dir)
            os.close(temp_fd)
            try:
                download_file(url, temp_path)
                os.replace(temp_path, path)
            finally:
                if osp.exists(temp_path):
                    os.remove(temp_path)

        if image_downloads:
            with ThreadPoolExecutor(max_workers=32) as executor:
                list(executor.map(download_image, image_downloads))

        return pd.DataFrame(rows)

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]

        image_path = self.dump_image(line)
        answer_type = line['answer_type']
        if answer_type == 'json':
            format_hint = 'Final Answer: <valid minified JSON only>'
        elif answer_type in ('integer', 'float'):
            format_hint = 'Final Answer: <number only>'
        else:
            format_hint = 'Final Answer: <short answer only>'

        prompt = (
            'You are given one text-rich image and one question.\n'
            'Solve the problem step by step based on the image.\n'
            'First output the solution steps in numbered form, then output the final answer '
            'on its own line.\n'
            'Use this format strictly:\n'
            'Step 1: ...\n'
            'Step 2: ...\n'
            f'{format_hint}\n'
            'Do not add explanation, units, citations, or markdown after the final answer line '
            'unless '
            'the requested answer itself requires them.\n'
            f'Question: {line["question"]}'
        )
        image_paths = image_path if isinstance(image_path, list) else [image_path]
        return [dict(type='text', value=prompt)] + [
            dict(type='image', value=path) for path in image_paths
        ]

    def _evaluate_rpcs(self, data, judge_kwargs):
        judge_name = judge_kwargs.get('model')
        if not judge_name:
            warnings.warn(
                'OCR-MetaReasoning RPCS requires a judge model; reporting MRMS only.',
                UserWarning,
            )
            return None

        judge_config = dict(judge_kwargs)
        nproc = int(judge_config.pop('nproc', 4) or 4)
        judge_config.pop('model', None)
        judge_config.setdefault('temperature', 0)
        judge_config.setdefault('top_p', 1.0)
        judge_config.setdefault('max_tokens', 2048)
        model = build_judge(model=judge_name, **judge_config)

        safe_name = re.sub(r'[^A-Za-z0-9_.-]+', '_', str(judge_name))
        cache_file = get_intermediate_file_path(
            eval_file=data.attrs.get('_eval_file', ''),
            suffix=f'_rpcs_{safe_name}_tmp',
            target_format='pkl',
        )
        cache = load(cache_file) if cache_file and osp.exists(cache_file) else {}
        if not isinstance(cache, dict):
            cache = {}

        judge_status = ['skipped'] * len(data)
        rpcs = [0.0] * len(data)
        criterion_scores = {criterion: [0.0] * len(data) for criterion in RPCS_CRITERIA}
        rationales = [''] * len(data)
        judge_raw = [''] * len(data)
        tasks, task_keys, task_positions = [], [], []
        for position, (_, row) in enumerate(data.iterrows()):
            prediction = row.get('prediction')
            valid = (
                pd.notna(prediction)
                and str(prediction).strip()
                and INFER_FAIL_MSG not in str(prediction)
            )
            process = _strip_final_answer_lines(str(prediction)) if valid else ''
            if not process:
                continue

            index = str(row['index'])
            prediction_hash = hashlib.sha256(str(prediction).encode('utf-8')).hexdigest()
            cache_key = f'{index}:{prediction_hash}'
            cached = cache.get(cache_key)
            if isinstance(cached, dict) and cached.get('judge_status') == 'success':
                result = cached
                task_positions.append(position)
                task_keys.append(cache_key)
                tasks.append(None)
                cache[cache_key] = result
                continue

            task_row = row.to_dict()
            task_row['prediction'] = str(prediction)
            tasks.append(dict(model=model, row=task_row,
                              image_path=osp.join(self.img_root, str(row['image_path']))))
            task_keys.append(cache_key)
            task_positions.append(position)

        # Cached successes are applied directly; only uncached/failed calls are sent.
        pending_tasks, pending_keys, pending_positions = [], [], []
        for task, key, position in zip(tasks, task_keys, task_positions):
            if task is None:
                result = cache[key]
            else:
                pending_tasks.append(task)
                pending_keys.append(key)
                pending_positions.append(position)
                continue
            judge_status[position] = result.get('judge_status', 'fail')
            rpcs[position] = float(result.get('rpcs', 0))
            for criterion in RPCS_CRITERIA:
                criterion_scores[criterion][position] = float(
                    (result.get('criterion_scores') or {}).get(criterion, 0)
                )
            rationales[position] = json.dumps(result.get('rationale', {}), ensure_ascii=False)
            judge_raw[position] = str(result.get('raw', ''))

        if pending_tasks:
            results = track_progress_rich(
                _rpcs_judge_call,
                pending_tasks,
                nproc=nproc,
                save=cache_file,
                keys=pending_keys,
            )
            for result, position in zip(results, pending_positions):
                judge_status[position] = result.get('judge_status', 'fail')
                rpcs[position] = float(result.get('rpcs', 0))
                for criterion in RPCS_CRITERIA:
                    criterion_scores[criterion][position] = float(
                        (result.get('criterion_scores') or {}).get(criterion, 0)
                    )
                rationales[position] = json.dumps(result.get('rationale', {}), ensure_ascii=False)
                judge_raw[position] = str(result.get('raw', ''))

        data['rpcs'] = rpcs
        data['rpcs_normalized'] = [value / 4.0 for value in rpcs]
        data['rpcs_judge_status'] = judge_status
        data['rpcs_rationale'] = rationales
        data['rpcs_judge_raw'] = judge_raw
        for criterion in RPCS_CRITERIA:
            data[f'rpcs_{criterion}'] = criterion_scores[criterion]

        return {
            'data': data,
            'judge_model': judge_name,
            'cache_file': cache_file,
        }

    def evaluate(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        data.attrs['_eval_file'] = eval_file
        required = {'prediction', 'answer', 'meta_reasoning_type', 'answer_type', 'metric'}
        assert required <= set(data)

        data['predicted_answer'] = [
            extract_final_answer(prediction, answer_type)
            for prediction, answer_type in zip(data['prediction'], data['answer_type'])
        ]
        data['score'] = [
            score_prediction(prediction, answer, metric, answer_type)
            for prediction, answer, metric, answer_type in zip(
                data['predicted_answer'], data['answer'], data['metric'], data['answer_type']
            )
        ]
        valid_prediction = (
            data['prediction'].notna()
            & data['prediction'].astype(str).ne('')
            & ~data['prediction'].astype(str).str.contains(INFER_FAIL_MSG, regex=False)
        )
        successful = data[valid_prediction]
        by_type = successful.groupby('meta_reasoning_type')['score'].mean().to_dict()
        expected_types = ('meta_deductive', 'meta_inductive', 'meta_abductive')
        missing_types = [name for name in expected_types if name not in by_type]
        mrms = None if any(name not in by_type for name in expected_types) else sum(
            by_type[name] for name in expected_types
        ) / len(expected_types)

        def group_score(column):
            return {
                str(name): float(score)
                for name, score in successful.groupby(column)['score'].mean().items()
            }

        answer_forms = successful['answer_type'].map(
            lambda x: 'numeric' if x in ('integer', 'float') else x
        )
        answer_type_score = {
            str(form): float(score)
            for form, score in successful.groupby(answer_forms)['score'].mean().items()
        }

        ability_taxonomy = {
            f'{ability}::{taxonomy}': float(score)
            for (ability, taxonomy), score in successful.groupby(
                ['meta_reasoning_type', 'reasoning_taxonomy']
            )['score'].mean().items()
        }
        result = {
            'sample_count': len(data),
            'success_count': len(successful),
            'fail_count': len(data) - len(successful),
            'MRMS': mrms,
            'ability_macro_score': float(sum(by_type.values()) / len(by_type)) if by_type else 0.0,
            'missing_meta_reasoning_types': missing_types,
            'overall_micro_score': float(successful['score'].mean()) if len(successful) else 0.0,
            'meta_reasoning_type_score': by_type,
            'answer_type_score': answer_type_score,
            'answer_type_detail_score': group_score('answer_type'),
            'reasoning_taxonomy_score': group_score('reasoning_taxonomy'),
            'ability_taxonomy_subscore': ability_taxonomy,
        }

        rpcs_eval = self._evaluate_rpcs(data, judge_kwargs)
        if rpcs_eval is None:
            result.update({
                'RPCS': None,
                'RPCS_percent': None,
                'RPCS_status': 'skipped_no_judge',
            })
        else:
            data = rpcs_eval['data']
            scorable_rpcs = data[data['rpcs_judge_status'].isin(['success', 'skipped'])]
            rpcs_normalized = scorable_rpcs['rpcs_normalized']
            rpcs_by_type = scorable_rpcs.groupby('meta_reasoning_type')['rpcs_normalized'].mean().to_dict()
            criterion_pass_rate = {
                criterion: float(scorable_rpcs[f'rpcs_{criterion}'].mean())
                for criterion in RPCS_CRITERIA
            }
            rpcs_score = float(rpcs_normalized.mean()) if len(rpcs_normalized) else 0.0
            result.update({
                'RPCS': rpcs_score,
                'RPCS_percent': rpcs_score * 100,
                'RPCS_status': 'complete',
                'RPCS_judge_model': rpcs_eval['judge_model'],
                'RPCS_judge_success_count': int((data['rpcs_judge_status'] == 'success').sum()),
                'RPCS_judge_fail_count': int((data['rpcs_judge_status'] == 'fail').sum()),
                'RPCS_skipped_count': int((data['rpcs_judge_status'] == 'skipped').sum()),
                'RPCS_meta_reasoning_type_score': {
                    str(name): float(score) for name, score in rpcs_by_type.items()
                },
                'RPCS_criterion_pass_rate': criterion_pass_rate,
            })

        detail_path = get_intermediate_file_path(eval_file, '_score_detail')
        dump(data.drop(columns=['image'], errors='ignore'), detail_path)
        score_path = get_intermediate_file_path(eval_file, '_score', 'json')
        dump(result, score_path)
        return result
