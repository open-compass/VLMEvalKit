from collections import defaultdict
from math import isfinite

import pandas as pd

from vlmeval.smp import load

MMVET_IMAGE_TOKEN = '<image>'

# Verbatim from the official MM-Vet v2 evaluator (v2/mm-vet-v2_evaluator.py).
MMVET_V2_PROMPT = """Compare the ground truth and prediction from AI models, to give a correctness score for the prediction. <image> in the question indicates where an image is. <AND> in the ground truth means it is totally right only when all elements in the ground truth are present in the prediction, and <OR> means it is totally right when any one element in the ground truth is present in the prediction. The correctness score is 0.0 (totally wrong), 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, or 1.0 (totally right). Just complete the last space of the correctness score.

| Question | Ground truth | Prediction | Correctness |
| --- | --- | --- | --- |
| What is x in the equation?<image> | -1 <AND> -5 | x = 3 | 0.0 |
| What is x in the equation?<image> | -1 <AND> -5 | x = -1 | 0.5 |
| What is x in the equation?<image> | -1 <AND> -5 | x = -5 | 0.5 |
| What is x in the equation?<image> | -1 <AND> -5 | x = -5 or 5 | 0.5 |
| What is x in the equation?<image> | -1 <AND> -5 | x = -1 or x = -5 | 1.0 |
| Can you explain this meme?<image> | This meme is poking fun at the fact that the names of the countries Iceland and Greenland are misleading. Despite its name, Iceland is known for its beautiful green landscapes, while Greenland is mostly covered in ice and snow. The meme is saying that the person has trust issues because the names of these countries do not accurately represent their landscapes. | The meme talks about Iceland and Greenland. It's pointing out that despite their names, Iceland is not very icy and Greenland isn't very green. | 0.4 |
| Can you explain this meme?<image> | This meme is poking fun at the fact that the names of the countries Iceland and Greenland are misleading. Despite its name, Iceland is known for its beautiful green landscapes, while Greenland is mostly covered in ice and snow. The meme is saying that the person has trust issues because the names of these countries do not accurately represent their landscapes. | The meme is using humor to point out the misleading nature of Iceland's and Greenland's names. Iceland, despite its name, has lush green landscapes while Greenland is mostly covered in ice and snow. The text 'This is why I have trust issues' is a playful way to suggest that these contradictions can lead to distrust or confusion. The humor in this meme is derived from the unexpected contrast between the names of the countries and their actual physical characteristics. | 1.0 |
"""


def build_mmvet_gpt4_prompt(line):
    question = line['question']
    gt = str(line['answer'])
    prediction = str(line['prediction'])
    image_note = ''
    if MMVET_IMAGE_TOKEN in question:
        image_note = f'{MMVET_IMAGE_TOKEN} in the question indicates where an image is.\n'
        if pd.isna(line['answer']):
            gt = ''
    prompt = f"""
Compare the ground truth and prediction from AI models, to give a correctness score for the prediction.
{image_note}<AND> in the ground truth means it is totally right
only when all elements in the ground truth are present in the prediction,
and <OR> means it is totally right when any one element in the ground truth is present in the prediction.
The correctness score is 0.0 (totally wrong), 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, or 1.0 (totally right).
Just complete the last space of the correctness score.

Question | Ground truth | Prediction | Correctness
--- | --- | --- | ---
What is x in the equation? | -1 <AND> -5 | x = 3 | 0.0
What is x in the equation? | -1 <AND> -5 | x = -1 | 0.5
What is x in the equation? | -1 <AND> -5 | x = -5 | 0.5
What is x in the equation? | -1 <AND> -5 | x = -5 or 5 | 0.5
What is x in the equation? | -1 <AND> -5 | x = -1 or x = -5 | 1.0
Can you explain this meme? | This meme is poking fun at the fact that the names of the countries
Iceland and Greenland are misleading. Despite its name, Iceland is known for its beautiful green landscapes,
while Greenland is mostly covered in ice and snow. The meme is saying that the person has trust issues
because the names of these countries do not accurately represent their landscapes. |
The meme talks about Iceland and Greenland. It's pointing out that despite their names,
Iceland is not very icy and Greenland isn't very green. | 0.4
Can you explain this meme? | This meme is poking fun at the fact that the names of the countries
Iceland and Greenland are misleading. Despite its name, Iceland is known for its beautiful green landscapes,
while Greenland is mostly covered in ice and snow. The meme is saying that the person has trust issues
because the names of these countries do not accurately represent their landscapes. |
The meme is using humor to point out the misleading nature of Iceland's and Greenland's names.
Iceland, despite its name, has lush green landscapes while Greenland is mostly covered in ice and snow.
The text 'This is why I have trust issues' is a playful way to suggest
that these contradictions can lead to distrust or confusion.
The humor in this meme is derived from the unexpected contrast between the names of the countries
and their actual physical characteristics. | 1.0
"""
    gpt4_prompt = prompt + '\n' + ' | '.join(
        [question, gt.replace('<AND>', ' <AND> ').replace('<OR>', ' <OR> '), prediction, ''])
    return gpt4_prompt


def MMVet_auxeval(model, line):
    def float_cvt(s):
        try:
            return float(s)
        except ValueError:
            return None

    prompt = build_mmvet_gpt4_prompt(line)
    log = ''
    retry = 5
    for i in range(retry):
        output = model.generate(prompt, temperature=i * 0.5)
        score = float_cvt(output)
        if score is None:
            log += f'Try {i}: output is {output}, failed to parse.\n'
        elif not isfinite(score) or score < 0 or score > 1:
            log += f'Try {i}: output is {output}, invalid score: {score}.\n'
        else:
            log += 'Succeed'
            return dict(log=log, score=score)
    log += 'All 5 retries failed.\n'
    return dict(log=log, score=0.0)


def build_mmvet_v2_gpt4_prompt(line):
    """Build the official MM-Vet v2 judge prompt for one graded sample."""
    question = line['question']
    gt = '' if pd.isna(line['answer']) else str(line['answer'])
    prediction = str(line['prediction'])
    return MMVET_V2_PROMPT + '| ' + ' | '.join([
        question.replace('\n', '<br>'),
        gt.replace('<AND>', ' <AND> ').replace('<OR>', ' <OR> ').replace('\n', '<br>'),
        prediction.replace('\n', '<br>'),
        '',
    ])


def MMVetV2_auxeval(model, line):
    """Grade one MM-Vet v2 sample the way the official evaluator does.

    The official script reads the first space-separated token of the reply. After a parse
    failure it re-asks with a digit hint at the same temperature, raises the temperature by
    0.5 for the following attempts, and records 0.0 once the attempts run out.
    """

    def float_cvt(s):
        try:
            return float(s.split(' ')[0].strip())
        except (IndexError, ValueError):
            return None

    prompt = build_mmvet_v2_gpt4_prompt(line)
    hint = '\n\nPredict the correctness of the answer (digit): '
    log = ''
    retry = 5
    for i in range(retry):
        temperature = 0.0 if i < 2 else (i - 1) * 0.5
        output = model.generate(prompt if i == 0 else prompt + hint, temperature=temperature)
        score = float_cvt(output)
        if score is None:
            log += f'Try {i}: output is {output}, failed to parse.\n'
        elif not isfinite(score) or score < 0 or score > 1:
            log += f'Try {i}: output is {output}, invalid score: {score}.\n'
        else:
            log += 'Succeed'
            return dict(log=log, score=score)
    log += 'All 5 retries failed.\n'
    return dict(log=log, score=0.0)


def MMVet_acc(result_file, extra_capabilities=()):
    data = load(result_file)
    # Capability scores and capability-integration scores are two separate tables, as in the
    # official MM-Vet evaluators. Sharing one counter between them counts every sample whose
    # integration is a single capability (e.g. 'rec') twice in that capability's score.
    tot = defaultdict(int)
    score = defaultdict(int)
    category_tot = defaultdict(int)
    category_score = defaultdict(int)
    lt = len(data)
    cate2_list = []
    cate_list = ['rec', 'ocr', 'know', 'gen', 'spat', 'math', *extra_capabilities]
    for i in range(lt):
        item = data.iloc[i]
        cate = item['category']
        cate2 = cate.replace(',', '_')
        if cate2 not in cate2_list:
            cate2_list.append(cate2)
        grade = float(item['score'])
        for capa in cate_list:
            if capa in cate:
                tot[capa] += 1
                score[capa] += grade
        tot['Overall'] += 1
        category_tot[cate2] += 1
        score['Overall'] += grade
        category_score[cate2] += grade

    res = defaultdict(list)
    res2 = defaultdict(list)
    category_tot['Overall'] = tot['Overall']
    category_score['Overall'] = score['Overall']
    cate_list.append('Overall')
    cate2_list.append('Overall')
    for k in cate_list:
        if not tot[k]:
            continue
        res['Category'].append(k)
        res['tot'].append(tot[k])
        res['acc'].append(score[k] / tot[k] * 100)
    for v in cate2_list:
        if not category_tot[v]:
            continue
        res2['Category'].append(v)
        res2['tot'].append(category_tot[v])
        res2['acc'].append(category_score[v] / category_tot[v] * 100)
    res = pd.DataFrame(res)
    res2 = pd.DataFrame(res2)
    return res, res2
