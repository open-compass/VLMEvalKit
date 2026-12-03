"""Deterministic lexical and numeric scoring for MMVet and MMVet_Hard."""

import string
import unicodedata
from math import isfinite

import pandas as pd

from vlmeval.smp import INFER_FAIL_MSG, dump, load_prediction_file
from .judge_cache import get_judge_detail_file, get_judge_score_file

_CAPABILITIES = ('rec', 'ocr', 'know', 'gen', 'spat', 'math')
_ARTICLES = frozenset(('a', 'an', 'the'))
_PUNCTUATION = str.maketrans({char: ' ' for char in string.punctuation if char not in '.-/'})
_STOP_WORDS = frozenset((
    'a', 'an', 'the', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'of', 'in',
    'on', 'at', 'to', 'for', 'with', 'by', 'from', 'as', 'that', 'this', 'these',
    'those', 'it', 'its', 'and', 'or', 'not', 'no', 'yes', 'i', 'you', 'he', 'she',
    'they', 'we', 'there', 'here', 'which', 'who', 'what', 'when', 'where', 'why',
    'how', 'has', 'have', 'had', 'do', 'does', 'did', 'can', 'could', 'will', 'would',
    'should', 'may', 'might', 'must', 'than', 'then', 'so', 'because', 'also',
))
_NUMBER_WORDS = {
    'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8,
    'nine': 9, 'ten': 10, 'eleven': 11, 'twelve': 12, 'thirteen': 13, 'fourteen': 14,
    'fifteen': 15, 'sixteen': 16, 'seventeen': 17, 'eighteen': 18, 'nineteen': 19,
    'twenty': 20, 'thirty': 30, 'forty': 40, 'fifty': 50, 'sixty': 60,
    'seventy': 70, 'eighty': 80, 'ninety': 90, 'hundred': 100, 'thousand': 1000,
}


def _number(token):
    token = token.rstrip('.')
    try:
        return float(token)
    except ValueError:
        numerator, slash, denominator = token.partition('/')
        if slash:
            try:
                return float(numerator) / float(denominator)
            except (ValueError, ZeroDivisionError):
                return None
    return None


def _numeric_value(token):
    number = _number(token)
    if number is None:
        return _NUMBER_WORDS.get(token)
    return number if isfinite(number) else None


def _normalize(text):
    text = unicodedata.normalize('NFKC', text).lower()
    text = text.replace(',', '').replace('%', ' percent ').translate(_PUNCTUATION)
    tokens = [token if _number(token) is not None else token.strip('.') for token in text.split()]
    tokens = [token for token in tokens if token]
    without_articles = [token for token in tokens if token not in _ARTICLES]
    return ' '.join(without_articles or tokens)


def _content_tokens(tokens):
    return {token for token in tokens if len(token) > 2 and token not in _STOP_WORDS}


def _split_claim(answer):
    """Split a generation reference into its claim and optional rationale."""
    answer = answer.strip()
    for separator in ('. ', '? ', '! ', '\n'):
        pos = answer.find(separator)
        if 5 < pos < len(answer) - 10:
            return answer[:pos + 1].strip(), answer[pos + 1:].strip()
    return answer, ''


def _coverage(reference, prediction_tokens):
    reference_tokens = _content_tokens(_normalize(reference).split())
    return len(reference_tokens & prediction_tokens) / len(reference_tokens) if reference_tokens else 0.0


def _matches(alternative, prediction, prediction_tokens, prediction_numbers):
    alternative = _normalize(alternative)
    if not alternative:
        return False
    if alternative == prediction:
        return True

    number = _numeric_value(alternative)
    if number is not None and any(
        abs(value - number) <= max(0.01, abs(number) * 0.01) for value in prediction_numbers
    ):
        return True

    tokens = alternative.split()
    if len(tokens) <= 8 and all(token in prediction_tokens for token in tokens):
        return True
    content = _content_tokens(tokens)
    return len(content) >= 3 and len(content & prediction_tokens) / len(content) >= 0.7


def _score_answer(answer, prediction, capabilities):
    if INFER_FAIL_MSG in prediction:
        return 0.0, 0.0, None
    prediction = _normalize(prediction)
    if not prediction:
        return 0.0, 0.0, None

    prediction_tokens = set(prediction.split())
    prediction_numbers = [
        value for token in prediction_tokens if (value := _numeric_value(token)) is not None
    ]
    is_generation = 'gen' in capabilities
    claim, rationale = _split_claim(answer) if is_generation else (answer, '')
    groups = [[alternative for alternative in part.split('<OR>') if alternative.strip()]
              for part in claim.split('<AND>')]
    groups = [group for group in groups if group]
    matched = sum(any(_matches(alt, prediction, prediction_tokens, prediction_numbers) for alt in group)
                  for group in groups)
    fraction = matched / len(groups) if groups else 0.0

    if not is_generation:
        return float(fraction == 1.0), fraction, None

    if '<AND>' not in claim and '<OR>' not in claim:
        fraction = _coverage(claim, prediction_tokens)
    if not rationale:
        return float(fraction >= 0.70), min(1.0, fraction / 0.40), None

    recall = _coverage(rationale, prediction_tokens)
    score = 2 * fraction * recall / (fraction + recall) if fraction + recall else 0.0
    return float(fraction >= 0.30 and recall >= 0.20), score, recall


def _aggregate(name, rows):
    count = len(rows)
    return {
        'Category': name,
        'tot': count,
        'Acc': round(rows['acc'].mean() * 100, 2) if count else 0.0,
        'Score': round(rows['score'].mean() * 100, 2) if count else 0.0,
    }


def evaluate_programmatic(eval_file):
    """Write per-question scores and capability summaries for a prediction table."""
    data = load_prediction_file(eval_file)
    capabilities = data['category'].fillna('').map(
        lambda value: set(str(value).replace(',', ' ').split()) & set(_CAPABILITIES)
    )
    answers = data['answer'].fillna('').astype(str)
    predictions = data['prediction'].fillna('').astype(str)
    data[['acc', 'score', 'recall']] = pd.DataFrame(
        (_score_answer(answer, prediction, caps) for answer, prediction, caps in zip(
            answers, predictions, capabilities)),
        columns=['acc', 'score', 'recall'],
        index=data.index,
    )
    dump(data, get_judge_detail_file(eval_file, 'mmvet', 'programmatic'))

    rows = []
    for capability in _CAPABILITIES:
        mask = capabilities.map(lambda caps: capability in caps)
        if mask.any():
            rows.append(_aggregate(capability, data[mask]))
    overall = _aggregate('Overall', data)
    scores = pd.DataFrame([*rows, overall])
    dump(scores, get_judge_score_file(eval_file, 'programmatic', 'csv'))

    groups = capabilities.map(lambda caps: ','.join(sorted(caps)) or '(none)')
    fine = [_aggregate(category, group) for category, group in data.groupby(groups, sort=False)]
    fine.sort(key=lambda row: -row['tot'])
    dump(pd.DataFrame([*fine, overall]), get_judge_score_file(eval_file, 'programmatic_fine', 'csv'))
    return scores
