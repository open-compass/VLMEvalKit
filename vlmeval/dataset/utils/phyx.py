import ast
import re

import pandas as pd

from vlmeval.smp import load

FAIL_MSG = 'Failed to obtain answer via API.'

# ************** Answer Evaluation ****************


def get_ICE():
    example_1 = """
Ground truth answer: 502 \n
Predicted answer: The mass of block (B) is:
[
\\boxed{ 50 \\sqrt{101} }
] \n
Judegement: 1
"""

    example_2 = """
Ground truth answer: 46.3 kN \n
Predicted answer: The tension ( T_B ) in the cable is approximately:
[
\\boxed{46300 }
] \n
Judegement: 1
"""

    example_3 = """
Ground truth answer: 12 m/s \n
Predicted answer: The speed of the box after 2.00 seconds is:
[
\\boxed{11.3, \\text{m/s}}
] \n
Judegement: 0
"""

    example_4 = """
Ground truth answer: 36.00 kg \n
Predicted answer: The mass of the hanging block ( m_2 ) must be approximately:
[
\\boxed{36.1, \\text\\{kg\\}}
] \n
Judegement: 1
"""

    example_5 = """
Ground truth answer: 3.2 m \n
Predicted answer: The stuntman and villain slide approximately \\frac\\{10\\}{3.1415} meters**.
Judegement: 1
"""

    return [example_1, example_2, example_3, example_4, example_5]


def get_ICE_MC():
    example_1 = """
Ground truth answer: A \n
Predicted answer: A \n
Judegement: 1
"""

    example_2 = """
Ground truth answer: B \n
Predicted answer: A \n
Judegement: 0
"""

    example_3 = """
Ground truth answer: C \n
Predicted answer: ### Step 1: Calculate ( l_1 )
The lightbulb is ( 2.50, \\text\\{m\\}) above the floor, and the bottom of the mirror is (0.50, \\text\\{m\\}) \
above the floor. The vertical distance from the lightbulb to the bottom of the mirror is:
[
\\Delta y_1 = 2.50, \\text\\{m\\} - 0.50, \\text\\{m\\} = 2.00, \\text\\{m\\}.
] \n
Judegement: 0
"""

    example_4 = """
Ground truth answer: D \n
Predicted answer: The correct option is D. \n
Judegement: 1
"""

    return [example_1, example_2, example_3, example_4]


def build_phyx_gpt4_prompt(line, pred):
    task_description = """
Please read the following example. Given predicted answer and ground truth answer,
compare the these two answers, then ONLY output judegement 1/0 for matched/unmatched at the end of the prompt.
If the meaning is expressed in the same way, it is also considered consistent, for example, 0.5m and 50cm.
If the given predicted mentions "approximately", then allow the Approximation Error, \
such as 0.49 and approximately 0.5, 0.81 and approximately 0.8. \n
"""
    gt_answer = line['answer']
    prompt = task_description
    examples = get_ICE()
    for example in examples:
        prompt += example + '\n'
    prompt += 'Ground truth answer: {} \n'.format(gt_answer)
    prompt += 'Predicted answer: {} \n'.format(pred)
    prompt += 'Judegement:'
    return prompt


def build_phyx_gpt4_prompt_MC(line, pred):
    task_description = """
Please read the following example. Given predicted answer and ground truth answer for Multi-Choice question.
The ground truth answer would be A/B/C/D. The predicted answer would be some words containing A/B/C/D.
Please compare the these two answers, then ONLY output judegement 1/0 for matched/unmatched at the end of the prompt. \n
"""
    gt_answer = line['answer']
    prompt = task_description
    examples = get_ICE_MC()
    for example in examples:
        prompt += example + '\n'
    prompt += 'Ground truth answer: {} \n'.format(gt_answer)
    prompt += 'Predicted answer: {} \n'.format(pred)
    prompt += 'Judegement:'
    return prompt


def mapping_str(input):
    d = {r"\dfrac": r"\frac", r"\pi": "3.14"}
    output = input
    for k, v in d.items():
        try:
            output = output.replace(k, v)
        except Exception:
            pass
    return output


def safe_literal_eval(s):
    s = s.strip()
    try:
        return ast.literal_eval(s)
    except Exception:
        pass
    if not s.startswith("{"):
        s = "{" + s
    if not s.endswith("}"):
        s = s + "}"
    s = re.sub(r'([{,]\s*)([^"\{\}\:\,\s]+)\s*:', r'\1"\2":', s)
    try:
        return ast.literal_eval(s)
    except Exception:
        return None


def _coerce_prediction_str(prediction):
    if prediction is None:
        return ''
    if isinstance(prediction, str):
        return prediction.strip()
    try:
        if pd.isna(prediction):
            return ''
    except (TypeError, ValueError):
        pass
    return str(prediction).strip()


def _strip_choice_wrappers(text):
    text = text.strip()
    text = re.sub(r'\\(?:text|mathrm|mathbf|textbf|operatorname)\s*\{([^{}]*)\}', r'\1', text)
    return text.strip().strip('$').strip()


_MC_EXPLICIT_PATTERNS = [
    re.compile(
        r'\b(?:correct|final|best|right)\s+(?:answer|option|choice)[\*`_\s]*'
        r'(?:is|would\s+be|should\s+be|:|：|=)\s*'
        r'(?:option\s+|choice\s+)?[\*`_\(\[\s]*([A-D])(?![A-Za-z])',
        re.IGNORECASE,
    ),
    re.compile(
        r'\b(?:the\s+)?(?:answer|option|choice)[\*`_\s]*'
        r'(?:is|would\s+be|should\s+be|:|：|=)\s*'
        r'(?:option\s+|choice\s+)?[\*`_\(\[\s]*([A-D])(?![A-Za-z])',
        re.IGNORECASE,
    ),
    re.compile(
        r'(?:^|[\s\*`\(\[])(?:option\s+|choice\s+)?([A-D])(?![A-Za-z])[\*`\)\]\s]*'
        r'is\s+(?:the\s+)?(?:correct|right|best|final)\b',
        re.IGNORECASE,
    ),
]


def _extract_mc_choice(pred):
    if not pred:
        return None
    boxed = extract_boxed_content(pred)
    if boxed is not None:
        cleaned = _strip_choice_wrappers(boxed)
        match = re.fullmatch(r'[\(\[\s]*([A-D])[\)\]\.\s]*', cleaned, re.IGNORECASE)
        if match:
            return match.group(1).upper()

    explicit_matches = []
    for pattern in _MC_EXPLICIT_PATTERNS:
        for match in pattern.finditer(pred):
            explicit_matches.append((match.start(), match.group(1).upper()))
    if explicit_matches:
        explicit_matches.sort(key=lambda item: item[0])
        return explicit_matches[-1][1]

    match = re.fullmatch(r'[\*`\(\[\s]*([A-D])[\*`\)\]\.\s]*', pred.strip(), re.IGNORECASE)
    if match:
        return match.group(1).upper()

    matches = re.findall(r'(?:^|[\s\*\(\[])([A-D]):', pred)
    if matches:
        return matches[-1].upper()
    return None


def _contains_standalone_answer(pred, gt):
    gt_stripped = gt.strip()
    if not gt_stripped:
        return False
    if gt_stripped.lower() == pred.strip().lower():
        return True
    if re.fullmatch(r'\d+(?:\.\d+)?', gt_stripped):
        pattern = rf'(?<![A-Za-z0-9.\-]){re.escape(gt_stripped)}(?![A-Za-z0-9.])'
    else:
        pattern = rf'(?<![A-Za-z0-9.]){re.escape(gt_stripped)}(?![A-Za-z0-9.])'
    return re.search(pattern, pred) is not None


def _parse_judge_verdict(res):
    if isinstance(res, bool):
        return int(res)
    if isinstance(res, (int, float)) and res in (0, 1):
        return int(res)
    if isinstance(res, str):
        stripped = res.strip()
        if stripped == '1':
            return 1
        if stripped == '0':
            return 0
        labelled = re.findall(r'judg(?:e)?ment\s*[:：]?\s*([01])\b', res, flags=re.IGNORECASE)
        if labelled:
            return int(labelled[-1])
        leading = re.match(r'^([01])\b', stripped)
        if leading:
            return int(leading.group(1))
        tokens = re.findall(r'\b([01])\b', res)
        if tokens:
            return int(tokens[-1])
    return None


def extract_boxed_content(s):
    if not isinstance(s, str):
        return None
    marker = r'\boxed{'
    pos = 0
    last_content = None
    while True:
        start = s.find(marker, pos)
        if start == -1:
            break
        content_start = start + len(marker)
        depth = 0
        closed = False
        for i in range(content_start, len(s)):
            ch = s[i]
            if ch == '{':
                depth += 1
            elif ch == '}':
                if depth == 0:
                    last_content = s[content_start:i]
                    pos = i + 1
                    closed = True
                    break
                depth -= 1
        if not closed:
            pos = content_start
    return last_content


def PhyX_auxeval(model, line):
    log = ''
    retry = 5

    gt_answer = str(line['answer'])
    prediction = _coerce_prediction_str(line['prediction'])

    # try extract final answer using re rules
    tmp = PhyX_process_line(line)

    if tmp["extracted"] == "Fail to Call API":
        log += "Fail to Call API"
        prediction = "Fail to Call API"
        return dict(log=log, res=0, extracted=prediction)

    if tmp["extracted"] != "SAME as predict":
        prediction = tmp["extracted"]

    # judge via LLM
    if gt_answer.strip().lower() == prediction.strip().lower():
        return dict(log="Matched at string level", res=1, extracted=prediction)

    prompt = build_phyx_gpt4_prompt(line, prediction)
    for i in range(retry):
        res = model.generate(prompt, temperature=i * 0.5)
        if FAIL_MSG in res:
            log += f'Try {i}: answer and prediction are {gt_answer} and {prediction}, failed to compare.\n'
        else:
            log += 'Compared at semantic level. '
            verdict = _parse_judge_verdict(res)
            if verdict == 1:
                log += "Semantic equal via LLM."
                return dict(log=log, res=1, extracted=prediction)
            elif verdict == 0:
                log += "LLM judgement {}".format(res)
                return dict(log=log, res=0, extracted=prediction)
    log += 'All 5 retries failed.\n'
    return dict(log=log, res=0, extracted=prediction)


def PhyX_auxeval_MC(model, line):
    log = ''
    retry = 5

    gt_answer = str(line['answer'])
    prediction = _coerce_prediction_str(line['prediction'])

    tmp = PhyX_process_line_MC(line)

    if tmp["extracted"] == "Fail to Call API":
        log += "Fail to Call API"
        prediction = "Fail to Call API"
        return dict(log=log, res=0, extracted=prediction)

    if tmp["extracted"] != "SAME as predict":
        prediction = tmp["extracted"]

    # match at string level
    if gt_answer.strip().lower() == prediction.strip().lower():
        return dict(log="Matched at string level", res=1, extracted=prediction)
    else:
        # prediction is A/B/C/D, then labeled as unmatch
        if prediction.strip() in ["A", "B", "C", "D"]:
            return dict(log="Unmatched at string level", res=0, extracted=prediction)

    prompt = build_phyx_gpt4_prompt_MC(line, prediction)
    for i in range(retry):
        res = model.generate(prompt, temperature=i * 0.5)
        if FAIL_MSG in res:
            log += f'Try {i}: answer and prediction are {gt_answer} and {prediction}, failed to compare.\n'
        else:
            log += 'Compared at semantic level. '
            verdict = _parse_judge_verdict(res)
            if verdict == 1:
                log += "Semantic equal via LLM."
                return dict(log=log, res=1, extracted=prediction)
            elif verdict == 0:
                log += "LLM judgement {}".format(res)
                return dict(log=log, res=0, extracted=prediction)
    log += 'All 5 retries failed.\n'
    return dict(log=log, res=0, extracted=prediction)


def PhyX_acc(result_file):
    data = load(result_file)
    lt = len(data)
    res = {}
    hit = 0
    for i in range(lt):
        item = data.iloc[i]
        cate = item['category']
        if cate in res.keys():
            res[cate].append(item['res'])
        else:
            res[cate] = [item['res']]
        hit += item['res']

    final_res = {}
    final_res["Overall Acc"] = hit / lt
    for k, v in res.items():
        final_res[k] = sum(v) / len(v)
    df = pd.DataFrame(final_res, index=[0])
    return df


def PhyX_process_line(line):
    ret = {}

    answers = str(line['answer'])

    ret["index"] = line["index"]
    ret['gt'] = answers

    # with reasoning, extract content part
    prediction_str = _coerce_prediction_str(line['prediction'])
    with_reasoning = False
    try:
        pred_dict = safe_literal_eval(prediction_str)
        if isinstance(pred_dict, dict) and 'content' in pred_dict and pred_dict['content'] != "":
            ret['pred'] = _coerce_prediction_str(pred_dict['content'])
            with_reasoning = True
    except Exception:
        pass

    if not with_reasoning:
        ret['pred'] = prediction_str

    if ret['pred'] == FAIL_MSG:
        ret['match'] = 0
        ret["extracted"] = "Fail to Call API"
        return ret

    boxed_answer = extract_boxed_content(ret['pred'])
    if boxed_answer is not None:
        boxed_answer = mapping_str(boxed_answer)
        ret["extracted"] = boxed_answer
    else:
        pattern = (r'\b(?:final\s+answer|correct\s+answer)\b[^:：]*[:：]\s*(.*?)'
                   r'(?=\n\s*(?:final|correct)\s+answer\b|\n\n\n|\Z)')
        flags = re.IGNORECASE | re.DOTALL
        matches = list(re.finditer(pattern, ret['pred'], flags=flags))
        if matches:
            extracted_answer = mapping_str(matches[-1].group(1))
            ret["extracted"] = extracted_answer
        else:
            ret["extracted"] = "SAME as predict"

    if ret['gt'].strip().lower() == ret["extracted"].strip().lower():
        ret['match'] = 1
        return ret

    if ret["extracted"] == "SAME as predict" and _contains_standalone_answer(ret['pred'], ret['gt']):
        ret['match'] = 1
        return ret

    # unmatch at string level
    ret['match'] = 0
    return ret


def PhyX_process_line_MC(line):
    ret = {}

    answers = str(line['answer'])

    ret["index"] = line["index"]
    ret['gt'] = answers
    ret['pred'] = _coerce_prediction_str(line['prediction'])

    if ret['pred'] == FAIL_MSG:
        ret['match'] = 0
        ret["extracted"] = "Fail to Call API"
        return ret

    extracted_answer = _extract_mc_choice(ret['pred'])
    if extracted_answer is not None:
        ret["extracted"] = extracted_answer
        ret['match'] = int(ret['gt'].strip().lower() == extracted_answer.strip().lower())
        return ret

    ret["extracted"] = "SAME as predict"
    ret['match'] = int(ret['gt'].strip().lower() == ret['pred'].strip().lower())
    return ret
