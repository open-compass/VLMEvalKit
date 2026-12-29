import runpy
import sys
import unittest
from unittest.mock import Mock, patch

# Load only the scorer, without importing the model registry.
with patch.dict(sys.modules, {'vlmeval.smp.file': Mock(), 'vlmeval.utils': Mock()}):
    evaluate = runpy.run_path('vlmeval/dataset/utils/ocr_reasoning.py')['OcrR_auxeval']


class TestReasoningRating(unittest.TestCase):

    def setUp(self):
        self.model = Mock()
        self.row = dict(question='How many?',
                        reasoning='Count the labels.',
                        prediction='3',
                        question_type='open',
                        answer_type='integer',
                        answer='3')

    def test_retry_out_of_range_ratings(self):
        self.model.generate.side_effect = ['[[11]]', '[[0]]', 'Rating: [[10]]']
        result = evaluate(self.model, self.row)
        self.assertEqual(result['reason_score'], 1.0)
        self.assertEqual(self.model.generate.call_count, 3)

    def test_missing_rating_preserves_direct_answer(self):
        self.model.generate.return_value = 'No rating'
        with self.assertWarnsRegex(UserWarning, 'No valid'):
            result = evaluate(self.model, self.row)
        self.assertEqual(self.model.generate.call_count, 6)
        self.assertEqual(result['reason_score'], 0.0)
        self.assertEqual(result['res'], 3)

    def test_missing_rating_still_extracts_answer(self):
        self.row['prediction'] = 'There are three labels.'
        self.model.generate.side_effect = ['No rating'] * 6 + ['3']
        with self.assertWarnsRegex(UserWarning, 'No valid'):
            result = evaluate(self.model, self.row)
        self.assertEqual(result['reason_score'], 0.0)
        self.assertEqual(result['res'], '3')

    def test_valid_rating_needs_no_retry(self):
        self.model.generate.return_value = 'Rating: [[1]]'
        self.assertEqual(evaluate(self.model, self.row)['reason_score'], 0.1)
        self.model.generate.assert_called_once()
