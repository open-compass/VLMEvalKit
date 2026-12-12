import ast
import json
import math
import re

# Upstream reference:
# https://github.com/ddlBoJack/MMAR/blob/a355584b33638e48462c817a7c001db1c54f6eb2/code/evaluation.py
UPSTREAM_EVAL_COMMIT = 'a355584b33638e48462c817a7c001db1c54f6eb2'


def clean_inline_text(value):
    """Normalize inline whitespace (tabs/newlines) to single spaces."""
    if value is None:
        return ''
    if isinstance(value, float) and math.isnan(value):
        return ''
    return re.sub(r'\s+', ' ', str(value)).strip()


def parse_choices(value):
    """Parse stored choice lists safely without iterating over raw strings."""
    if isinstance(value, (list, tuple)):
        return [str(x) for x in value]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            try:
                parsed = ast.literal_eval(text)
            except (SyntaxError, ValueError) as err:
                raise ValueError(f'Failed to parse MMAR choices: {value!r}') from err
        if isinstance(parsed, (list, tuple)):
            return [str(x) for x in parsed]
    raise ValueError(f'Expected list/tuple or serialized list for MMAR choices, got {type(value)}')


def string_match(answer, prediction, choices):
    """Logic-equivalent port of ddlBoJack/MMAR string_match (a355584b).

    Adds only explicit None/NaN guards and str() coercion for DataFrame inputs;
    tokenization and set-matching logic are unchanged from upstream evaluation.py.
    """

    def tokenize(text):
        return set(re.findall(r'\b\w+\b', text.lower()))

    if prediction is None or (isinstance(prediction, float) and math.isnan(prediction)):
        prediction_str = ''
    else:
        prediction_str = str(prediction)

    if answer is None or (isinstance(answer, float) and math.isnan(answer)):
        answer_str = ''
    else:
        answer_str = str(answer)

    prediction_tokens = tokenize(prediction_str)
    answer_tokens = tokenize(answer_str)

    if not prediction_tokens:
        return False

    incorrect_tokens = set()
    for choice in choices:
        choice_tokens = tokenize(str(choice))
        if choice_tokens != answer_tokens:
            incorrect_tokens.update(choice_tokens - answer_tokens)

    cond1 = answer_tokens.issubset(prediction_tokens)
    cond2 = prediction_tokens.isdisjoint(incorrect_tokens)
    return cond1 and cond2


def classify_format_issue(prediction, choices):
    """Diagnostic-only classification of prediction formatting issues.

    Does not affect official string_match scoring. The ``letter_only`` label is
    primarily useful when evaluating custom prompts or models that ignore the
    verbatim-choice instruction.
    """
    text = clean_inline_text(prediction)
    if not text:
        return 'empty'
    match = re.fullmatch(r'\(?([A-Za-z])\)?\.?', text)
    if match:
        letter = match.group(1).upper()
        max_ord = ord('A') + max(len(choices), 1) - 1
        choice_texts = {clean_inline_text(c).upper() for c in choices}
        if ord('A') <= ord(letter) <= max_ord and letter not in choice_texts:
            return 'letter_only'
    return 'none'
