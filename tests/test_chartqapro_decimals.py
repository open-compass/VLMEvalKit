import unittest
from pathlib import Path
from runpy import run_path


class ChartQAProDecimalTest(unittest.TestCase):

    def test_leading_decimal_points(self):
        path = Path(__file__).resolve().parents[1] / 'vlmeval/dataset/utils/chartqapro.py'
        evaluate = run_path(str(path))['evaluate_predictions_chartqapro']
        for target, prediction, expected in [
            ('5', '.5', 0.0),
            ('0.5', '.5.', 1.0),
            ('.5', '5', 0.0),
            ('.5%', '0.5%', 1.0),
            ('5', 5, 1.0),
            ('blue', '...Blue...', 1.0),
        ]:
            with self.subTest(target=target, prediction=prediction):
                row = {'Answer': [target], 'prediction': prediction, 'Question Type': 'Factoid', 'Year': ['NO']}
                self.assertEqual(evaluate([row]), {'Factoid': expected, 'Overall': expected})
