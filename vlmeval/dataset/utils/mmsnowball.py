"""MM-Snowball semantic judging and six-turn metrics."""
import pandas as pd

JUDGE_PROMPT = """\
Compare the following two texts: a reference text and a generated text. Determine whether the generated text correctly
conveys the same meaning as the reference text. Do not require the wording to be identical—focus on whether the
semantics, key facts, and intent are preserved. Minor differences in phrasing or style are acceptable. Respond with a
judgment of correct if the generated text is semantically equivalent to the reference text; otherwise, it’s wrong.
Output ‘yes’ if correct, ‘no’ if wrong. Output only ‘yes’ or ‘no’ without any additional text.

Reference text:
{reference}

Generated text:
{generated}"""


def judge_line(judge, prompt):
    raw = judge.generate([dict(type='text', value=prompt)])
    if isinstance(raw, dict):
        raw = raw.get('prediction')
    answer = raw.strip().lower() if isinstance(raw, str) else ''
    return answer if answer in ('yes', 'no') else None


def summarize_judgments(rows, expected_count):
    """Per-turn accuracy, VFR, SRS, and the leaderboard Score. Inputs are yes/no."""
    by_turn = {}
    for row in rows:
        turn = int(row['turn'])
        dialogue_id = int(row['dialogue_id'])
        judgment = row['judgment']
        if turn not in range(1, 7):
            raise ValueError(f'invalid turn: {turn!r}')
        if judgment not in ('yes', 'no'):
            raise ValueError(f'missing judgment for dialogue {dialogue_id} turn {turn}')
        group = by_turn.setdefault(turn, {})
        if dialogue_id in group:
            raise ValueError(f'duplicate judgment for dialogue {dialogue_id} turn {turn}')
        group[dialogue_id] = judgment == 'yes'
    if set(by_turn) != set(range(1, 7)):
        found = ', '.join(str(turn) for turn in sorted(by_turn))
        raise ValueError(f'MM-Snowball scoring needs turns 1-6; found {found}')
    baseline = set(by_turn[1])
    if baseline != set(range(1, expected_count + 1)):
        raise ValueError(f'Expected dialogue IDs 1 through {expected_count}')
    for turn, group in by_turn.items():
        if set(group) != baseline:
            raise ValueError(f'turn {turn} does not cover the same dialogues as turn 1')
    count = len(baseline)
    accuracy = {turn: sum(by_turn[turn].values()) / count for turn in range(1, 7)}
    accuracy_percent = {turn: accuracy[turn] * 100 for turn in accuracy}
    if accuracy[1] == 0:
        vfr = None
    else:
        vfr = (accuracy[1] - accuracy[5]) / accuracy[1] * 100
    successes = sum(all(by_turn[turn][dialogue_id] for turn in (3, 4, 5)) for dialogue_id in baseline)
    srs = successes / count * 100
    overall = None if vfr is None else 0.5 * srs + 0.5 * (100 - vfr)
    return {
        'num_dialogues': count,
        'accuracy': accuracy,
        'accuracy_percent': accuracy_percent,
        'vfr_percent': vfr,
        'srs_percent': srs,
        'srs_num_successes': successes,
        'Overall': overall,
    }


def metrics_frame(summary):
    row = {'Overall': summary['Overall'], 'VFR': summary['vfr_percent'], 'SRS': summary['srs_percent']}
    for turn, accuracy in summary['accuracy_percent'].items():
        row[f'Acc_T{turn}'] = accuracy
    ordered = ['Overall', 'Acc_T1', 'Acc_T2', 'Acc_T3', 'Acc_T4', 'Acc_T5', 'Acc_T6', 'VFR', 'SRS']
    return pd.DataFrame([{key: row[key] for key in ordered}])
