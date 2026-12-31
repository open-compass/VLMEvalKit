import unittest
from pathlib import Path
from runpy import run_path

import pandas as pd


class HRBenchReportTest(unittest.TestCase):

    def test_average_counts_only_cycles_with_the_category(self):
        # Load the standalone scoring helper without importing model backends.
        path = Path(__file__).resolve().parents[1] / 'vlmeval/dataset/utils/hrbench.py'
        report_acc_hrbench = run_path(str(path))['report_acc_hrbench']
        data = pd.DataFrame({
            'cycle_category': [0, 0, 0, 1],
            'category': ['single', 'cross', 'cross', 'cross'],
            'hit': [1, 1, 1, 0],
        })

        report = report_acc_hrbench(data)
        averages = report[report['cycle'] == 'Average'].set_index('type')['accuracy']

        # The single category has one observed cycle. Both cross cycles get equal weight.
        self.assertEqual(averages.to_dict(), {'single': 1.0, 'cross': 0.5, 'all': 0.5})
