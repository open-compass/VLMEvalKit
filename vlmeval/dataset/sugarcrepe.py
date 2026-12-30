"""SugarCrepe in the two caption orders used by the authors for GPT-4V."""

import os.path as osp
import re
from pathlib import Path

import pandas as pd
from filelock import FileLock

from vlmeval.smp import LMUDataRoot, download_file, dump, load, md5
from vlmeval.smp.file import get_intermediate_file_path, load_prediction_file
from .image_base import ImageBaseDataset


class SugarCrepe(ImageBaseDataset):
    """See https://github.com/RAIVNLab/sugar-crepe/tree/main/gpt-4v-results."""

    TYPE = 'VQA'
    force_use_dataset_prompt = True
    PASS_K_HIT_COL = 'hit'
    REVISION = '0047054b243992f0fad63d6f64f7544862daf846'
    SPLITS = {
        'add_att': '3ade4c82e75e17bca41ef3506da5fd78',
        'add_obj': 'f0eb153e985391d6970b533c23d036cc',
        'replace_att': '15b90617dbdc54609ca4481f7a52d7b3',
        'replace_obj': 'eb5268471ca481d268165841f41e7e55',
        'replace_rel': '4cd56b43c6d57bcccb0be43de47bf72b',
        'swap_att': '3f176d4fff9d02c985d35bc6a389cdb9',
        'swap_obj': '45b3a3b54358d7a4ba2c7bcda4e294e7',
    }

    @classmethod
    def supported_datasets(cls):
        return ['SugarCrepe']

    def load_data(self, dataset):
        root = Path(LMUDataRoot()) / dataset
        root.mkdir(parents=True, exist_ok=True)
        rows = []
        for split, checksum in self.SPLITS.items():
            path = str(root / f'{split}.json')
            with FileLock(path + '.lock'):
                if not osp.exists(path):
                    url = f'https://raw.githubusercontent.com/RAIVNLab/sugar-crepe/{self.REVISION}/data/{split}.json'
                    download_file(url, path)
                if md5(path) != checksum:
                    raise ValueError(f'Unexpected SugarCrepe annotations. Check {path} against {self.REVISION}.')
            for key, item in load(path).items():
                pos, neg = item['caption'], item['negative_caption']
                for answer, first, second in [('(1)', pos, neg), ('(2)', neg, pos)]:
                    question = (f'Which caption best describes the image?\n(1) {first}\n (2) {second}\n'
                                'Output (1) or (2).')
                    rows.append({
                        'index': len(rows),
                        'category': split,
                        'pair_id': f'{split}_{key}',
                        'image_path': osp.join(self.img_root, item['filename']),
                        'question': question,
                        'answer': answer,
                    })
        return pd.DataFrame(rows)

    def build_prompt(self, line):
        messages = super().build_prompt(line)
        if not osp.isfile(messages[0]['value']):
            raise FileNotFoundError(f'Place the COCO 2017 validation images in {self.img_root}.')
        return messages

    @staticmethod
    def _choice(prediction):
        text = str(prediction).strip()
        if re.fullmatch(r'[12](?:\.0+)?', text):
            return f'({text[0]})'
        choices = set(re.findall(r'\([12]\)', text))
        return choices.pop() if len(choices) == 1 else None

    def evaluate(self, eval_file, **judge_kwargs):
        predictions = load_prediction_file(eval_file).set_index('index')['prediction']
        if not predictions.index.is_unique:
            raise ValueError('Duplicate SugarCrepe prediction index.')
        data = self.data.set_index('index').loc[predictions.index].copy()
        data['prediction'] = predictions
        data['hit'] = predictions.map(self._choice) == data['answer']
        pairs = data.pivot(index=['category', 'pair_id'], columns='answer', values='hit')
        if pairs.empty or len(pairs.columns) != 2 or pairs.isna().any().any():
            raise ValueError('SugarCrepe requires both caption orders for every evaluated pair.')

        def scores(category, group):
            return {
                'Category': category,
                'Pairs': len(group),
                'PositiveFirst': group['(1)'].mean() * 100,
                'NegativeFirst': group['(2)'].mean() * 100,
                'Overall': group.to_numpy().mean() * 100,
                'BothCorrect': group.all(axis=1).mean() * 100,
            }

        rows = [scores('Overall', pairs)]
        rows.extend(scores(name, group) for name, group in pairs.groupby(level='category'))
        result = pd.DataFrame(rows)
        dump(data.reset_index(), get_intermediate_file_path(eval_file, '_results'))
        dump(result, get_intermediate_file_path(eval_file, '_acc', 'csv'))
        return result
