"""Answer parsing and scoring utilities for the OmniBench benchmark.

Attribution:
    ``parse_multi_choice_response`` originates from MMMU
    (``MMMU-Benchmark/MMMU@51ce7f3e``, ``eval/eval_utils.py``, Apache-2.0) and is
    reused by OmniBench
    (``multimodal-art-projection/OmniBench@1f14e7f49c9a06ff21804d8b5a5c87a116a94361``,
    ``answer_parsing.py``). This module provides a pure-stdlib port (no numpy) whose
    logic is kept identical to the upstream implementation so that scores reproduce
    the official ``answer_parsing.py`` / ``calculate_metrics.py`` results exactly.
"""

import json
import math
from typing import List, Tuple

ALL_CHOICES = ['A', 'B', 'C', 'D']


def _is_missing(value) -> bool:
    """Return True if ``value`` is ``None`` or a float NaN (e.g. an empty TSV cell)."""
    return value is None or (isinstance(value, float) and math.isnan(value))


def parse_choices(choices_cell) -> List[str]:
    """Parse the ``options`` cell of an OmniBench record into a list of 4 strings.

    Args:
        choices_cell: A ``list`` / ``tuple`` of options, or a JSON-encoded list string
            (as stored in the TSV file).

    Returns:
        A list of exactly 4 option strings.

    Raises:
        ValueError: If the cell cannot be decoded or is not a list of 4 non-empty strings.
    """
    if isinstance(choices_cell, (list, tuple)):
        parsed = list(choices_cell)
    elif isinstance(choices_cell, str):
        try:
            parsed = json.loads(choices_cell)
        except (TypeError, ValueError) as err:
            raise ValueError(f'Failed to decode choices as JSON: {choices_cell!r}') from err
    else:
        raise ValueError(f'Unsupported choices type: {type(choices_cell).__name__}')

    if not isinstance(parsed, list):
        raise ValueError(f'Choices must decode to a list, got {type(parsed).__name__}')
    if len(parsed) != 4:
        raise ValueError(f'Expected exactly 4 choices, got {len(parsed)}')
    for idx, choice in enumerate(parsed):
        if not isinstance(choice, str) or not choice.strip():
            raise ValueError(f'Choice at position {idx} must be a non-empty string, got {choice!r}')
    return [str(c) for c in parsed]


def parse_multi_choice_response(response, all_choices, index2ans, default_answer='N/A', do_strip=False) -> str:
    """Parse the prediction from the generated response.

    Return the predicted index, e.g. ``A``, ``B``, ``C``, ``D``.
    https://github.com/MMMU-Benchmark/MMMU/blob/51ce7f3e829c16bb44bc5445782686b4c3508794/eval/eval_utils.py#L10

    Differences from upstream (none affect parsing of string responses):
        * ``None`` / NaN responses return the default answer instead of raising.
        * ``default_answer=None`` returns ``'N/A'`` instead of an unseeded
          ``random.choice`` so that evaluation is deterministic.
        * ``np.argmax`` is replaced by a stdlib ``max`` over indices, which has the same
          first-maximum tie-breaking behaviour.
    """
    fallback = 'N/A' if default_answer is None else default_answer
    if _is_missing(response):
        return fallback
    if not isinstance(response, str):
        response = str(response)

    if do_strip:
        for char in [',', '.', '!', '?', ';', ':', "'"]:
            response = response.strip(char)
    response = ' ' + response + ' '  # add space to avoid partial match

    index_ans = True
    ans_with_brack = False
    candidates = []
    for choice in all_choices:  # e.g., (A) (B) (C) (D)
        if f'({choice})' in response:
            candidates.append(choice)
            ans_with_brack = True

    # NOTE: Upstream Issue #8 -- for a response like "C. A pretty girl", the "A " pattern
    # below matches before the "C." pattern is ever checked, yielding "A". We intentionally
    # preserve this upstream parser behavior for 0.00% reproducibility against the official
    # OmniBench answer_parsing.py / calculate_metrics.py.
    if len(candidates) == 0:
        for choice in all_choices:  # e.g., A B C D
            if f'{choice} ' in response:
                candidates.append(choice)

    if len(candidates) == 0:
        for choice in all_choices:  # e.g., A. B. C. D.
            if f'{choice}.' in response:
                candidates.append(choice)

    # if all above doesn't get candidates, check if the content is larger than 5 tokens and try to parse the example
    if len(candidates) == 0 and len(response.split()) > 5:
        for index, ans in index2ans.items():
            if ans.lower() in response.lower():
                candidates.append(index)
                index_ans = False  # it's content ans.

    if len(candidates) == 0:  # still not get answer, use the deterministic default.
        pred_index = fallback
    elif len(candidates) > 1:
        start_indexes = []
        if index_ans:
            if ans_with_brack:
                for can in candidates:
                    index = response.rfind(f'({can})')
                    start_indexes.append(index)  # -1 will be ignored anyway
            else:
                for can in candidates:
                    index = response.rfind(f' {can} ')
                    start_indexes.append(index)
        else:
            for can in candidates:
                index = response.lower().rfind(index2ans[can].lower())
                start_indexes.append(index)
        # get the last one (first maximum on ties, identical to np.argmax)
        pred_index = candidates[max(range(len(start_indexes)), key=lambda i: start_indexes[i])]
    else:  # if only one candidate, use it.
        pred_index = candidates[0]

    return pred_index


def score_omnibench_prediction(prediction, options, answer_letter) -> Tuple[str, int, int]:
    """Score a single OmniBench prediction.

    Args:
        prediction: Raw model response.
        options: Sequence of the 4 option strings (ordered A-D).
        answer_letter: Ground-truth answer letter.

    Returns:
        A tuple ``(parsed, hit, invalid)`` where ``parsed`` is the parsed letter (or
        ``'N/A'``), ``hit`` is 1 if correct else 0, and ``invalid`` is 1 if the
        response could not be parsed else 0.
    """
    index2ans = {ALL_CHOICES[i]: options[i] for i in range(4)}
    parsed = parse_multi_choice_response(prediction, ALL_CHOICES, index2ans, default_answer='N/A')
    invalid = 1 if parsed == 'N/A' else 0
    gt = '' if _is_missing(answer_letter) else str(answer_letter).strip().upper()
    hit = 1 if (not invalid and parsed == gt) else 0
    return parsed, hit, invalid


def detect_image_ext(image_bytes: bytes) -> str:
    """Detect an image file extension from its magic bytes.

    Supports PNG, JPEG, WEBP and GIF.

    Raises:
        ValueError: If the format is not recognised.
    """
    header = bytes(image_bytes[:12])
    if header.startswith(b'\x89PNG\r\n\x1a\n'):
        return '.png'
    if header.startswith(b'\xff\xd8\xff'):
        return '.jpg'
    if header[:4] == b'RIFF' and header[8:12] == b'WEBP':
        return '.webp'
    if header.startswith(b'GIF87a') or header.startswith(b'GIF89a'):
        return '.gif'
    raise ValueError(f'Unrecognized image format (header={header[:12]!r})')
