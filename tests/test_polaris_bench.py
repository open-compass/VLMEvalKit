"""Offline tests for PolarisBench. Scoring tests use the optional official evaluator."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import pandas as pd
from PIL import Image

from vlmeval.dataset import PolarisBench, build_dataset
from vlmeval.dataset.utils.repeat import RepeatedDataset
from vlmeval.smp.file import INFER_FAIL_MSG


class TestPolarisBench(unittest.TestCase):

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.predictions = root / 'predictions.tsv'
        # Both tasks reuse the same instance ID. The two layouts can have different answers.
        self.records = []
        with ZipFile(root / 'images.zip', 'w') as images:
            for task, layout, answer in [
                ('sudoku', 'cartesian', 'A'),
                ('sudoku', 'polar', 'B'),
                ('word_search', 'cartesian', 'C'),
                ('word_search', 'polar', 'C'),
                ('word_search', 'hexagonal', 'D'),
                ('word_search', 'octagonal', 'D'),
            ]:
                member = f'images/{task}/{task}_{layout}.png'
                with images.open(member, 'w') as stream:
                    Image.new('RGB', (2, 2)).save(stream, format='PNG')
                self.records.append(
                    dict(task=task,
                         index='001',
                         question_type=layout,
                         image_path=member,
                         question=f'Question for {task} on {layout}',
                         answer=answer))
        (root / 'polaris_bench.json').write_text(json.dumps(self.records), encoding='utf-8')
        with patch.dict(os.environ, LMUData=str(root)):
            with patch.object(PolarisBench, '_download', side_effect=lambda name: str(root / name)):
                self.dataset = build_dataset('PolarisBench')

    def test_prompt_and_unique_indices(self):
        self.assertEqual(len(self.dataset), 6)
        self.assertTrue(self.dataset.data['index'].is_unique)
        self.assertEqual(self.dataset[1]['index'], 'sudoku::001::polar')
        image, text = self.dataset.build_prompt(1)
        self.assertEqual(image['type'], 'image')
        with Image.open(image['value']) as im:
            im.verify()
        self.assertEqual(text, dict(type='text', value='Question for sudoku on polar'))

    def test_official_score_and_pairs(self):
        try:
            from evaluation.evaluate import Evaluator
        except ImportError:
            self.skipTest('Install google-deepmind/polaris-bench to run the scoring test')

        frame = self.dataset.data[['index']].copy()
        frame['prediction'] = ['Answer: A', 'B', 'C', 'D', INFER_FAIL_MSG, '']
        # Drop a prediction and reorder the remaining rows.
        frame.iloc[:0:-1].to_csv(self.predictions, sep='\t', index=False)
        metrics = self.dataset.evaluate(str(self.predictions))
        self.assertEqual(metrics['Missing'], 3)
        self.assertEqual(metrics['Pairs'], 2)
        self.assertEqual(metrics['Both correct (%)'], 0)
        self.assertEqual(metrics['Overall'], 33.33)
        self.assertEqual(metrics['Cartesian'], 50)
        self.assertEqual(metrics['Polar'], 50)
        self.assertEqual(metrics['Cartesian - Polar'], 0)
        results = pd.read_csv(self.predictions.with_name('predictions_results.tsv'), sep='\t')
        self.assertEqual(results['hit'].tolist(), [False, True, True, False, False, False])
        expected = dict(zip(frame['index'], [None, 'B', 'C', 'D', None, None]))
        report = self.predictions.with_name('predictions_rating.json')
        self.assertEqual(json.loads(report.read_text(encoding='utf-8')), Evaluator(self.records).evaluate(expected))

        frame['prediction'] = ['A', 'B', 'C', 'D', 'D', 'D']
        frame.to_csv(self.predictions, sep='\t', index=False)
        metrics = self.dataset.evaluate(str(self.predictions))
        self.assertEqual(metrics['Both correct (%)'], 50)
        self.assertEqual(metrics['Cartesian - Polar'], 50)
        self.assertEqual(metrics['Overall'], 83.33)

        for indices in [['unknown'], [frame['index'][0]] * 2]:
            with self.subTest(indices=indices):
                pd.DataFrame(dict(index=indices, prediction='A')).to_csv(self.predictions, sep='\t', index=False)
                with self.assertRaises(ValueError):
                    self.dataset.evaluate(str(self.predictions))

    def test_json_coordinates(self):
        try:
            from evaluation.evaluate import Evaluator
        except ImportError:
            self.skipTest('Install google-deepmind/polaris-bench to run the scoring test')

        self.dataset.data.loc[0, 'answer'] = '(3, 5)'
        self.records[0]['answer'] = '(3, 5)'
        frame = self.dataset.data[['index']].copy()
        frame['prediction'] = [[3, 5], 'B', 'C', 'C', 'D', 'D']
        path = self.predictions.with_suffix('.json')
        frame.to_json(path, orient='records')
        metrics = self.dataset.evaluate(str(path))
        reference = Evaluator(self.records).evaluate(dict(zip(frame['index'], frame['prediction'])))
        self.assertEqual(metrics['Overall'], reference['summary']['overall_accuracy_percent'])
        self.assertEqual(metrics['Overall'], 100)
        self.assertEqual(metrics['Missing'], 0)

    def test_repeated_sampling(self):
        try:
            import evaluation.evaluate  # noqa: F401
        except ImportError:
            self.skipTest('Install google-deepmind/polaris-bench to run the scoring test')

        repeated = RepeatedDataset(self.dataset, 2)
        frame = repeated.data.copy()
        frame['prediction'] = frame['answer'].where(frame['sample_id'] == 0, 'Z')
        frame.to_csv(self.predictions, sep='\t', index=False)
        report = repeated.evaluate(str(self.predictions))
        self.assertEqual(report['Overall'], 50)
        self.assertEqual(report['pass@2'], 1)
        self.assertEqual(report['pass^2'], 0)
