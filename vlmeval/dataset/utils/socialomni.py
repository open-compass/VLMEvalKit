"""Subprocess entry point for the SocialOmni hosted-omni reference implementation."""
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path


def annotations(limit):
    data = repo / 'reproducibility/arxiv-v3/final_source/data'
    who = json.loads((data / 'level_1/dataset.json').read_text())
    when = json.loads((data / 'level_2/annotations_200.json').read_text())
    if isinstance(when, dict):
        when = when['data']
    how = [r for r in when if ev.gold_when(r) == 'YES']
    if (len(who), len(when), len(how)) != (2000, 200, 128):
        raise ValueError('Expected the SocialOmni arXiv v3 release')
    rows = []
    for r in who[:limit or None]:
        question = '\n'.join([ev.WHO, r['question'], *r['options']])
        rows.append(dict(task='who', sample_id=str(r['id']), video=r['video_path'],
                         cutoff=ev.who_cutoff(r['question']), question=question, answer=r['correct_answer']))
    for task, split in [('when', when), ('how', how)]:
        for r in split[:limit or None]:
            target = ev.participant(r)
            question = ev.WHEN.format(target=target) if task == 'when' else ev.HOW + '\nTarget participant: ' + target
            rows.append(dict(task=task, sample_id=r['video_id'], video=r['video_file'],
                             cutoff=ev.seconds(r['question_1']['timestamp']), question=question,
                             answer=ev.gold_when(r) if task == 'when' else ''))
    return [dict(index=i, **row) for i, row in enumerate(rows)]


async def clip(root, task, name, cutoff):
    level = 'level_1' if task == 'who' else 'level_2'
    source = ev.media_path(Path(os.environ['SOCIALOMNI_MEDIA']), level, name)
    video, _ = await ev.prefix(source, cutoff, Path(root) / 'prefixes')
    audio = subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'a:0', '-show_entries', 'stream=index',
        '-of', 'csv=p=0', str(video)
    ])
    if not audio.strip():
        raise ValueError(f'SocialOmni requires an audio track: {name}')
    return str(video.resolve())


async def score(output, rows):
    for row in rows:
        row['gold'] = row['answer']
        row['prediction'] = ev.parse_prediction(row['task'], row['text'])
    summary = ev.summarize(rows)
    result = {f'{task}_{key}': summary[task][key] for task in ('who', 'when')
              for key in ('accuracy', 'macro_f1', 'parse_failures', 'n')}
    when = [r for r in rows if r['task'] == 'when']
    how = [r for r in rows if r['task'] == 'how']
    contexts = json.loads((hosted / 'judge-contexts.json').read_text())
    specs = json.loads(Path(os.environ['SOCIALOMNI_JUDGES']).read_text())['judges']
    if len(specs) != 3 or {s['name'] for s in specs} != judge.PANELS['standard']:
        raise ValueError('Expected the official standard panel from judges.example.json')
    defaults = json.loads((hosted / 'judges.example.json').read_text())['judges']
    settings = {s['name']: s for s in defaults}
    for spec in specs:
        for field in ('model', 'include_modalities', 'enable_thinking', 'reasoning_effort'):
            if spec.get(field) != settings[spec['name']].get(field):
                raise ValueError(f'Keep {field} unchanged from the official standard panel')
    Path(output).mkdir(parents=True, exist_ok=True)
    scores = {}

    async def rate(spec):
        key = os.environ[spec['api_key_env']] if spec.get('api_key_env') else 'EMPTY'
        client = ev.StreamingClient(key, Path(output) / spec['name'], base_url=spec['base_url'],
                                    model=spec['model'], timeout=600, trust_env=True)
        for row in how:
            text = row['text'].strip()
            if not text:
                continue
            item = row['sample_id']
            response = await client.complete(
                [{'role': 'user', 'content': judge.prompt(contexts[item], text)}],
                temperature=0, top_p=1, max_tokens=8192, require_text=True,
                include_modalities=spec.get('include_modalities', True),
                enable_thinking=spec.get('enable_thinking'), reasoning_effort=spec.get('reasoning_effort'))
            value = response['text'].strip()
            if value not in judge.SCORES:
                raise ValueError(f"Invalid score from {spec['name']} for {item}")
            scores.setdefault(item, {})[spec['name']] = int(value)

    await asyncio.gather(*(rate(spec) for spec in specs))
    ev.atomic_json(Path(output) / 'scores.json', scores)
    if len(rows) != 2328:
        return {f'smoke_{key}': value for key, value in dict(result, how_n=len(how), judged=len(scores)).items()}
    metrics = judge.metrics(when, how, scores)
    if not metrics['complete']:
        raise ValueError('Incomplete SocialOmni judge results')
    return dict(result, **{key: metrics[key] for key in ('qgold', 'qens', 'cov_plus', 'qens_joint')})


if __name__ == '__main__':
    repo = Path(os.environ['SOCIALOMNI_REPO']).resolve()
    hosted = repo / 'evaluation/hosted-omni'
    sys.path.insert(0, str(hosted))
    import evaluate as ev
    import judge_eval as judge

    payload = json.load(sys.stdin)
    action = sys.argv[1]
    if action == 'annotations':
        result = annotations(payload)
    elif action == 'clip':
        result = asyncio.run(clip(*payload))
    elif action == 'score':
        result = asyncio.run(score(*payload))
    print(json.dumps(result))
