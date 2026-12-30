import json

import pytest

from vlmeval.dataset.simplevqa import _extract_verdict


@pytest.mark.parametrize(
    ('response', 'expected'),
    [
        ({'预测答案0': '答案不正确'}, '错误'),
        ({'预测答案0': '不完全正确'}, None),
        ({'预测答案0': '错误，但最终正确'}, None),
        ({'预测答案0': '正/确'}, None),
        ({'reason': '正确', '预测答案0': 'B'}, '错误'),
        ({'reason': '正确'}, None),
        ({'预测答案0': '结论：正确'}, '正确'),
        ({'预测答案0': '**B**'}, '错误'),
        ({'预测答案0': {'conclusion': 'C'}}, '未尝试'),
    ],
)
def test_extract_verdict_uses_only_the_requested_candidate(response, expected):
    assert _extract_verdict(json.dumps(response, ensure_ascii=False)) == expected
