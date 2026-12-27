import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'vlmeval/dataset'))
from meddoc_score import score  # noqa: E402


class TestMedDoc(unittest.TestCase):

    def setUp(self):
        self.refs = []
        for pair, (gold, noisy) in enumerate([('TNF-α', 'TNF-a'), ('0.5 μg', '05 μg')]):
            for ocr in (gold, noisy):
                self.refs.append(dict(index=len(self.refs), pair=pair, answer=gold, ocr=ocr))

    def evaluate(self, values):
        predictions = [dict(index=str(i), prediction=s, answer=s) for i, s in enumerate(values)]
        return score(self.refs, reversed(predictions))[0]

    def test_perfect_shuffled(self):
        m = self.evaluate([r['answer'] for r in self.refs])
        self.assertEqual((m['Overall'], m['RepairPrecision'], m['BothCorrect']), (1, 1, 1))
        self.assertEqual(m['OverCorrectionRate'], 0)

    def test_copy_no_edits(self):
        m = self.evaluate([r['ocr'] for r in self.refs])
        self.assertEqual((m['Overall'], m['ConservationRate'], m['RepairPrecision']), (0, 1, 0))

    def test_wrong_repair_and_collateral_edit(self):
        m = self.evaluate(['TNF-α', 'TNF-α', '0.5 mg', '0.5 μg!'])
        self.assertEqual((m['TrueErrorRecall'], m['ConservationRate'], m['Overall']), (.5, .5, .5))
        self.assertEqual(m['RepairPrecision'], 1 / 3)
        self.assertEqual(m['PositiveRepairPrecision'], .5)
        self.assertEqual(m['OverCorrectionRate'], .5)

    def test_no_normalization(self):
        m = self.evaluate(['TNF-Α', 'TNF-α ', '0.5 µg', '0.5  μg'])
        self.assertEqual((m['Fixed'], m['Preserved'], m['Overall']), (0, 0, 0))

    def test_micro_and_outer_space_diagnostics(self):
        m = self.evaluate(['TNF-α', 'TNF-α ', '0.5 µg', '\t0.5 µg\n'])
        self.assertEqual((m['TrueErrorRecall'], m['ConservationRate'], m['Overall']), (0, .5, 0))
        self.assertEqual((m['UnicodeCompatRecall'], m['UnicodeCompatConservation']), (1, 1))
        self.assertEqual(m['FormatOnly'], 3)

    def test_diagnostics_preserve_content(self):
        for bad in ['0.5 mg', '0.5 ug', '0.5  μg', '0.5 μG', '0.⁵ μg', '0.5 μg.', None]:
            with self.subTest(bad=bad):
                m = self.evaluate(['TNF-Α', 'TNF- α', bad, bad])
                self.assertEqual((m['UnicodeCompatRecall'], m['UnicodeCompatConservation']), (0, 0))
                self.assertEqual(m['FormatOnly'], 0)

    def test_keep_line_end_hyphen(self):
        refs = [dict(index=i, pair=1, ocr=s, answer='inter- nal') for i, s in enumerate(['inter- nal', 'inter nal'])]
        preds = [dict(index=i, prediction=s) for i, s in enumerate(['internal', 'inter-nal'])]
        _, rows = score(refs, preds)
        self.assertFalse(any(r['hit'] or r['compat_hit'] for r in rows))

    def test_unbalanced_rates_and_disjoint_pairs(self):
        m = self.evaluate(['TNF-a', 'TNF-α', '0.5 μg', '0.5 μg'])
        self.assertEqual(m['Overall'], 2 / 3)
        self.assertEqual(m['BothCorrect'], .5)
        m = self.evaluate(['TNF-a', 'TNF-α', '0.5 μg', '05 μg'])
        self.assertEqual((m['Overall'], m['BothCorrect']), (.5, 0))

    def test_abstention(self):
        m = self.evaluate([float('nan'), '', None, '  '])
        self.assertEqual((m['Empty'], m['Overall'], m['Changed']), (4, 0, 4))

    def test_invalid_prediction_indices(self):
        for indices in ([0, 1, 2], [0, 1, 2, 2], [0, 1, 2, 4]):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                score(self.refs, [dict(index=i, prediction='x') for i in indices])

    def test_invalid_references(self):
        for rows in ([], self.refs[:-1], self.refs * 2, [*self.refs[:-1], dict(self.refs[-1], answer='other')]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                score(rows, [])


if __name__ == '__main__':
    unittest.main()
