import importlib
import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch


class TestMMLongBenchDocQA(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Load the metric and its prompts without importing unrelated datasets or GPU and ROUGE dependencies.
        utils = ModuleType('mmlb_utils')
        utils.__path__ = [str(Path(__file__).resolve().parents[1] / 'vlmeval' / 'dataset' / 'utils')]
        with patch.dict(sys.modules, {'mmlb_utils': utils, 'torch': Mock(), 'rouge_score': Mock()}):
            cls.metrics = importlib.import_module('mmlb_utils.mmlongbench_metrics')

    def test_binary_judge_scores(self):
        judge = Mock()
        info = {'question': 'What color?', 'answer_format': 'String', 'llm_judge_client': judge}
        for response, expected in [
            ('[Score]: 1 point', 1.0),
            ('[Score]: 0 points\n[JSON]: {"answer_score": 1}', 0.0),
            ('[JSON]: {"answer_score": "1"}', 1.0),
            ('[Score]: 2 points', 0.0),
            ('[JSON]: {"answer_score": -1}', 0.0),
            ('[JSON]: {"answer_score": 0.5}', 0.0),
            ('[JSON]: {"answer_score": "NaN"}', 0.0),
            ('[JSON]: {"answer_score": null}', 0.0),
            ('[JSON]: {"answer_score": "invalid"}', 0.0),
            ('[JSON]: {"answer_score": true}', 0.0),
            ('[JSON]: {"answer_score": 1}', 1.0),
            ('No score', 0.0),
        ]:
            with self.subTest(response=response):
                judge.generate.return_value = response
                result = self.metrics.calculate_metrics('red', 'red', 'doc_qa_llm', extra_info=info)['doc_qa_llm']
                self.assertEqual(result['final_score'], expected)
                self.assertEqual(result['judge_result']['raw_output'], response)

    def test_list_judge_keeps_partial_credit(self):
        judge = Mock()
        judge.generate.return_value = '[JSON]: {"student_answer_count": 2, "covered_count": 1}'
        info = {'question': 'Which colors?', 'answer_format': 'List', 'llm_judge_client': judge}
        result = self.metrics.calculate_metrics('red, blue', '["red", "green"]', 'doc_qa_llm', extra_info=info)
        self.assertEqual(result['doc_qa_llm']['final_score'], 0.5)
