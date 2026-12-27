import runpy
import unittest
from pathlib import Path

# Load the scorer without importing the model registry.
scorer = runpy.run_path(str(Path(__file__).parents[1] / 'vlmeval/dataset/utils/chartx_eval.py'))


class TestChartXSCRM(unittest.TestCase):

    def test_wrong_sign_is_not_a_strict_match(self):
        scores = scorer['chartx_scrm_eval']([r'year\tchange\n2024\t20'], [r'year\tchange\n2024\t-20'])
        self.assertEqual(scores['AP50_Strict'], 0)
        self.assertEqual(scores['SCRM'], 0)

    def test_keep_row_and_column_labels_distinct(self):
        # Joining the fields would turn both label pairs into "abc".
        scores = scorer['chartx_scrm_eval']([r'row\tbc\na\t1'], [r'row\tc\nab\t1'])
        self.assertEqual(scores['AP50_Strict'], 0)

    def test_strict_uses_normalized_triples(self):
        pred = r'year\tPROFIT\n2024\t-20.00\n2023\t0\n2023\t0'
        ref = r'year\tProfit\n2023\t0\n2024\t-20'
        self.assertAlmostEqual(scorer['chartx_scrm_eval']([pred], [ref])['SCRM'], 1)

    def test_relative_error_uses_reference_magnitude(self):
        ref = [r'year\tchange\n2024\t-100']
        for value, expected in [(-105, 1), (-106, 0), (100, 0)]:
            with self.subTest(value=value):
                pred = [rf'year\tchange\n2024\t{value}']
                self.assertEqual(scorer['get_eval_list'](pred, ref, tol_word=0, tol_num=0.05), [expected])

    def test_empty_table_still_scores_zero(self):
        self.assertEqual(scorer['chartx_scrm_eval']([''], [''])['SCRM'], 0)
