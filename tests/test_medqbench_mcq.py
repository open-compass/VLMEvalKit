import unittest

from vlmeval.dataset.medqbench_mcq import MedqbenchMCQDataset


class TestMedqbenchMCQOptionExtraction(unittest.TestCase):

    def setUp(self):
        self.dataset = object.__new__(MedqbenchMCQDataset)

    def test_explicit_answer_phrases_precede_letter_fallback(self):
        cases = [
            ('I ruled out A. The answer is B.', 'B'),
            ('I eliminated C and chose Option d.', 'D'),
            ('I ruled out B. The ANSWER IS c.', 'C'),
            ('A', 'A'),
            ('b) moderate', 'B'),
            ('C: moderate', 'C'),
            ('I chose D.', 'D'),
        ]
        for prediction, expected in cases:
            with self.subTest(prediction=prediction):
                self.assertEqual(self.dataset._extract_option_letter(prediction), expected)


if __name__ == '__main__':
    unittest.main()
