import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from vlmeval.dataset.gsm8k_v import GSM8KVDataset
from vlmeval.dataset.hipho import HiPhODataset
from vlmeval.dataset.image_mcq import TreeBench
from vlmeval.dataset.medqbench_caption import MedqbenchCaptionDataset
from vlmeval.dataset.medqbench_mcq import MedqbenchMCQDataset
from vlmeval.dataset.medqbench_paired_description import MedqbenchPairedDescriptionDataset
from vlmeval.dataset.omtgbench import OMTGBench
from vlmeval.dataset.v2pbench import V2PBench
from vlmeval.smp import dump, get_intermediate_file_path, load


def write_tsv(path, rows):
    dump(pd.DataFrame(rows), str(path))


class TestTsvAuxiliaryPaths(unittest.TestCase):

    def setUp(self):
        repo_tmp = Path(__file__).resolve().parents[1] / 'tmp'
        repo_tmp.mkdir(exist_ok=True)
        self.tmpdir = tempfile.TemporaryDirectory(dir=repo_tmp)
        self.root = Path(self.tmpdir.name)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_intermediate_paths_support_prediction_formats(self):
        self.assertEqual(
            get_intermediate_file_path('/work/model.tsv', '_score', 'json'),
            '/work/model_score.json',
        )
        self.assertEqual(
            get_intermediate_file_path('/work/model.xlsx', '_score', 'json'),
            '/work/model_score.json',
        )
        self.assertEqual(
            get_intermediate_file_path('/work/model.json', '_score', 'json'),
            '/work/model_score.json',
        )

    def test_treebench_and_v2pbench_accept_tsv_predictions(self):
        tree_file = self.root / 'TreeBench_model.tsv'
        write_tsv(tree_file, [{
            'index': 0,
            'answer': 'A',
            'prediction': '<answer>A</answer>',
            'target_instances': '[]',
            'category': 'Perception/OCR',
        }])
        TreeBench.evaluate(str(tree_file))
        self.assertTrue((self.root / 'TreeBench_model_score.xlsx').is_file())
        self.assertTrue((self.root / 'TreeBench_model_rating.json').is_file())

        v2p_file = self.root / 'V2PBench_model.tsv'
        write_tsv(v2p_file, [{
            'index': 0,
            'answer': 'A',
            'prediction': 'A',
            'dimension': 1,
            'duration': 1,
        }])
        V2PBench.evaluate(str(v2p_file))
        self.assertTrue((self.root / 'V2PBench_model_score.xlsx').is_file())
        self.assertTrue((self.root / 'V2PBench_model_score.json').is_file())
        self.assertTrue((self.root / 'V2PBench_model_score.txt').is_file())

    def test_hipho_does_not_overwrite_tsv_predictions(self):
        rows = [{'index': 0, 'answer': '42', 'prediction': '42'}]
        eval_file = self.root / 'HiPhO_ALL_model.tsv'
        write_tsv(eval_file, rows)
        dataset = HiPhODataset.__new__(HiPhODataset)
        dataset.dataset_name = 'HiPhO_ALL'
        dataset._save_results(
            str(eval_file),
            {'total_score': 1.0},
            [{
                'fine_grained_score': 1.0,
                'coarse_grained_score': 1.0,
                'earned_points': 1.0,
                'marking_detailed_scores': [],
            }],
            pd.DataFrame(rows),
        )

        self.assertEqual(list(load(str(eval_file)).columns), ['index', 'answer', 'prediction'])
        self.assertTrue((self.root / 'HiPhO_ALL_model_score.json').is_file())
        self.assertTrue((self.root / 'HiPhO_ALL_model_detailed_results.json').is_file())
        self.assertTrue((self.root / 'HiPhO_ALL_model_detailed.xlsx').is_file())

    def test_gsm8k_all_mode_preserves_tsv_predictions(self):
        eval_file = self.root / 'GSM8K-V_model.tsv'
        write_tsv(eval_file, [
            {'index': 0, 'answer': 1, 'prediction': 'FINAL ANSWER: 1'},
            {'index': 1, 'answer': 2, 'prediction': 'FINAL ANSWER: 2'},
            {'index': 2, 'answer': 3, 'prediction': 'FINAL ANSWER: 3'},
        ])
        dataset = GSM8KVDataset.__new__(GSM8KVDataset)
        dataset.mode = 'all'
        dataset.modes_to_eval = ['text_only', 'visual_explicit', 'visual_implicit']

        with mock.patch.dict(os.environ, {'PRED_FORMAT': 'tsv'}):
            dataset.evaluate(str(eval_file))

        self.assertEqual(len(load(str(eval_file))), 3)
        for mode in dataset.modes_to_eval:
            self.assertTrue((self.root / f'GSM8K-V_model_{mode}.tsv').is_file())

    def test_score_json_is_derived_for_medq_mcq_and_omtg(self):
        medq_file = self.root / 'MedqbenchMCQ_model.tsv'
        write_tsv(medq_file, [{
            'index': 0,
            'answer': 'A',
            'prediction': 'A',
            'modality': 'CT',
        }])
        MedqbenchMCQDataset.__new__(MedqbenchMCQDataset).evaluate(str(medq_file))
        self.assertTrue((self.root / 'MedqbenchMCQ_model_score.json').is_file())

        omtg_file = self.root / 'OMTG_model.tsv'
        write_tsv(omtg_file, [{
            'index': 0,
            'answer': '0:00-0:10',
            'prediction': '0:00-0:10',
        }])
        dataset = OMTGBench.__new__(OMTGBench)
        dataset.dataset_name = 'OMTG'
        dataset.evaluate(str(omtg_file))
        self.assertTrue((self.root / 'OMTG_model_score.json').is_file())

    def _check_medq_description_score(self, module, dataset_cls, scorer_attr, filename, metrics):
        eval_file = self.root / filename
        write_tsv(eval_file, [{'index': 0, 'prediction': 'description'}])
        original_scorer = getattr(module, scorer_attr)

        class FakeScorer:
            def __init__(self, data, judge_model, **kwargs):
                self.length = len(data)

            def compute_scores(self, use_threading=False):
                return [{metric: 2.0 for metric in metrics} for _ in range(self.length)]

        import vlmeval.dataset.utils as dataset_utils

        with mock.patch.object(dataset_utils, 'build_judge', return_value=object()), \
                mock.patch.object(module, scorer_attr, FakeScorer):
            dataset_cls.evaluate(str(eval_file))

        self.assertIs(getattr(module, scorer_attr), original_scorer)
        self.assertTrue((self.root / f'{Path(filename).stem}_score.json').is_file())

    def test_medq_description_datasets_write_score_json(self):
        import vlmeval.dataset.medqbench_caption as caption_module
        import vlmeval.dataset.medqbench_paired_description as paired_module

        metrics = ['completeness', 'preciseness', 'consistency', 'quality_accuracy']
        self._check_medq_description_score(
            caption_module,
            MedqbenchCaptionDataset,
            'MedQBench_Caption_Scorer',
            'MedqbenchCaption_model.tsv',
            metrics,
        )
        self._check_medq_description_score(
            paired_module,
            MedqbenchPairedDescriptionDataset,
            'MedQBench_PairedDescription_Scorer',
            'MedqbenchPairedDescription_model.tsv',
            metrics,
        )


if __name__ == '__main__':
    unittest.main()
