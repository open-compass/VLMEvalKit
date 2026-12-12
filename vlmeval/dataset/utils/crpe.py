def is_correct(predict, answer):
    # predict是标准答案 answer是预测
    # An empty prediction (or answer) has no first character to compare and
    # would raise IndexError, aborting the whole CRPE evaluation.
    if not answer or not predict:
        return False
    if len(answer) == 1:
        return answer[0] == predict[0]
    elif len(answer) != 1 and answer[0] in ['A', 'B', 'C', 'D']:
        return answer[0] == predict[0]
    elif len(answer) != 1 and answer[0] not in ['A', 'B', 'C', 'D']:
        return predict[4:].lower() in answer.lower()
