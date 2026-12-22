import math
import re


def levenshtein_distance(s1, s2):
    if len(s1) > len(s2):
        s1, s2 = s2, s1

    distances = range(len(s1) + 1)
    for i2, c2 in enumerate(s2):
        distances_ = [i2 + 1]
        for i1, c1 in enumerate(s1):
            if c1 == c2:
                distances_.append(distances[i1])
            else:
                distances_.append(1 + min((distances[i1], distances[i1 + 1], distances_[-1])))
        distances = distances_
    return distances[-1]


def _vqa_score(predict, answers, *, chinese=False, case_sensitive=False):
    """Use the same short-answer and edit-distance rules for one or many references."""
    def normalize(value):
        if not isinstance(value, (str, int, float)):
            return ""
        text = str(value).strip().replace("\n", " ")
        if not case_sensitive:
            text = text.lower()
        return text.replace(" ", "") if chinese else text

    prediction = normalize(predict)
    references = answers if isinstance(answers, list) else [answers]
    best = 0
    for reference in references:
        answer = normalize(reference)
        if not answer:
            continue
        short = len(answer.split(",")) < 4 if chinese else len(answer.split()) < 5
        if short:
            if answer in prediction:
                return 1
        else:
            distance = levenshtein_distance(prediction, answer)
            similarity = 1 - distance / max(len(prediction), len(answer))
            if similarity >= 0.5:
                best = max(best, similarity)
    return best


def vqa_evaluation(predict, answers):
    return _vqa_score(predict, answers)


def cn_vqa_evaluation(predict, answers):
    return _vqa_score(predict, answers, chinese=True)


def vqa_evaluation_case_sensitive(predict, answers):
    return _vqa_score(predict, answers, case_sensitive=True)


def extract_first_number(string):
    match = re.search(r'\d+', string)
    if match:
        try:
            return int(match.group())
        except ValueError:
            # A runaway digit sequence can exceed the interpreter's conversion limit.
            return None
    return None


def counting_evaluation(predict, answers, eval_method):
    if isinstance(predict, float) and not math.isfinite(predict):
        return 0
    if not isinstance(predict, (int, float, str)):
        return 0

    prediction = str(predict).lower().strip().replace("\n", " ")
    references = answers if isinstance(answers, list) else [answers]
    if eval_method == "exact match":
        normalized = (str(answer).lower().strip().replace("\n", " ") for answer in references if answer is not None)
        return int(any(answer and answer in prediction for answer in normalized))

    if eval_method != "regression":
        return 0
    predicted_count = extract_first_number(prediction)
    if not predicted_count:
        return 0

    best = 0
    for answer in references:
        try:
            count = int(answer)
        except (TypeError, ValueError, OverflowError):
            continue
        if 0 < predicted_count < 2 * count:
            score = 1 - abs(predicted_count - count) / count
            if score > 0.5:
                best = max(best, score)
    return best


def math_expression_evaluation(predict, answers):
    score = 0
    if isinstance(answers, list):
        for j in range(len(answers)):
            answer = answers[j].strip().replace("\n", " ").replace(" ", "")
            predict = predict.strip().replace("\n", " ").replace(" ", "")
            if answer in predict:
                score = 1
    else:
        answers = answers.strip().replace("\n", " ").replace(" ", "")
        predict = predict.strip().replace("\n", " ").replace(" ", "")
        if answers in predict:
            score = 1
    return score


def remove_text_tags(latex_str):
    """
    Removes LaTeX \text{...} tags while keeping their content.

    :param latex_str: A string containing LaTeX expressions
    :return: The processed string with \text{...} tags removed
    """

    pattern = r'\\text\{([^{}]*)\}'

    processed_str = re.sub(pattern, r'\1', latex_str)

    return processed_str


def cn_math_expression_evaluation(predict, answers):
    score = 0

    assert len(answers) == 1
    answers = [remove_text_tags(answers[0])]
    predict = remove_text_tags(predict)

    if isinstance(answers, list):
        for j in range(len(answers)):
            answer = answers[j].strip().replace("\n", " ").replace(" ", "")
            predict = predict.strip().replace("\n", " ").replace(" ", "")
            if answer in predict:
                score = 1
    else:
        answers = answers.strip().replace("\n", " ").replace(" ", "")
        predict = predict.strip().replace("\n", " ").replace(" ", "")
        if answers in predict:
            score = 1
    return score


if __name__ == "__main__":
    test_predict = "apple pie and banana"
    test_answers = ["apple", "banana pie", "apple pie and orange"]

    vqa_score = vqa_evaluation(test_predict, test_answers)
    print(f"VQA evaluation score for predict '{test_predict}' and answers {test_answers}: {vqa_score}")
