import importlib.util
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_module(name, rel_path):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestOCRBenchV2CountingMetrics(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.vqa_metric = _load_module(
            'vlmeval_test_ocrbench_v2_vqa_metric',
            'vlmeval/dataset/utils/Ocrbench_v2/vqa_metric.py',
        )

    def test_counting_exact_match_uses_normalized_prediction(self):
        fn = self.vqa_metric.counting_evaluation
        self.assertEqual(fn('Five', ['five'], 'exact match'), 1)
        self.assertEqual(fn('There are\nFive items', ['there are five'], 'exact match'), 1)
        self.assertEqual(fn('5', ['5'], 'exact match'), 1)
        self.assertEqual(fn('Four', ['five'], 'exact match'), 0)


class TestOCRBenchV2PageOcrMetrics(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.page_ocr = _load_module(
            'vlmeval_test_ocrbench_v2_page_ocr_metric',
            'vlmeval/dataset/utils/Ocrbench_v2/page_ocr_metric.py',
        )

    def test_empty_pred_and_gt_does_not_divide_by_zero(self):
        metrics = self.page_ocr.cal_per_metrics('', '')
        self.assertEqual(metrics['edit_dist'], 0.0)
        self.assertEqual(metrics['f_measure'], 0.0)
        self.assertEqual(metrics['precision'], 0.0)
        self.assertEqual(metrics['recall'], 0.0)

    def test_whitespace_prediction_returns_numeric_scores(self):
        for pred in ('   ', '\n'):
            metrics = self.page_ocr.cal_per_metrics(pred, 'hello world')
            self.assertEqual(metrics['f_measure'], 0.0)
            self.assertEqual(metrics['precision'], 0.0)
            self.assertEqual(metrics['recall'], 0.0)
            score = (metrics['bleu'] + metrics['meteor'] + metrics['f_measure'] + (1 - metrics['edit_dist'])) / 4
            self.assertIsInstance(score, float)

    def test_exact_match_chinese_and_english(self):
        cn_metrics = self.page_ocr.cal_per_metrics('中文识别测试', '中文识别测试')
        self.assertEqual(cn_metrics['edit_dist'], 0.0)
        self.assertEqual(cn_metrics['f_measure'], 1.0)
        en_metrics = self.page_ocr.cal_per_metrics('hello world test', 'hello world test')
        self.assertEqual(en_metrics['edit_dist'], 0.0)
        self.assertEqual(en_metrics['f_measure'], 1.0)


if __name__ == '__main__':
    unittest.main()
