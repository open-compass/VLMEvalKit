import os.path as osp
import tempfile
import unittest

import pandas as pd

from vlmeval.dataset.utils.yorn import AMBER_rating
from vlmeval.smp import dump


class TestAMBERRating(unittest.TestCase):
    # AMBER reports the accuracy over all discriminative questions
    # (Accuracy = qa_correct_score / qa_correct_num in the official inference.py),
    # not the unweighted mean of the per-category accuracies.
    # https://github.com/junyangwang0410/AMBER

    def test_avg_acc_is_computed_over_all_questions(self):
        categories = (
            ['discriminative-hallucination'] * 4
            + ['discriminative-attribute-state'] * 2
            + ['discriminative-relation'] * 2
        )
        scores = [1, 1, 1, 0, 1, 0, 0, 0]
        data = pd.DataFrame({
            'index': list(range(len(categories))),
            'category': categories,
            'image_path': [f'AMBER_{i}.jpg' for i in range(len(categories))],
            'score': scores,
        })
        with tempfile.TemporaryDirectory() as tmpdir:
            score_file = osp.join(tmpdir, 'dummy_AMBER.tsv')
            dump(data, score_file)
            ret = AMBER_rating(score_file)
        self.assertAlmostEqual(float(ret['Existence'][0]), 75.0, places=4)
        self.assertAlmostEqual(float(ret['Attribute'][0]), 50.0, places=4)
        self.assertAlmostEqual(float(ret['Relation'][0]), 0.0, places=4)
        self.assertAlmostEqual(float(ret['Avg ACC'][0]), 50.0, places=4)


if __name__ == '__main__':
    unittest.main()
