"""FRAMED's frozen, zero-shot image/caption evaluation protocol."""

import json
from pathlib import Path

import pandas as pd

from vlmeval.smp import LMUDataRoot, download_file, dump, get_intermediate_file_path, load, md5
from ..image_base import ImageBaseDataset
from . import common


class FRAMED(ImageBaseDataset):
    """FRAMED: Where Is the Propaganda? No judge model is used."""

    TYPE = 'VQA'
    DEFAULT_JUDGE_MODEL = 'exact_matching'
    force_use_dataset_prompt = True
    DATASET_URL = {
        'FRAMED': 'https://huggingface.co/datasets/bilaljawaid980/FRAMED/resolve/main/vlmeval/FRAMED.tsv',
    }
    DATASET_MD5 = {'FRAMED': '912a5537097e343d0c28f25d54d02a3b'}
    METRIC_COLUMNS = {
        'framed_t1_f1': 'T1_q1_f1',
        'framed_td': 'TD_valid',
        'framed_miss_flip': 'miss_flip_rate',
        'framed_caption_blame': 'T2_caption_blame_rate',
        'framed_label_flip_accuracy': 'label_flip_accuracy',
        'framed_flip_accuracy': 'flip_accuracy',
    }

    def __init__(self, dataset='FRAMED', **kwargs):
        super().__init__(dataset=dataset, **kwargs)

    def load_data(self, dataset):
        """Avoid automatic large-TSV localization, which re-encodes JPEG images."""
        path = Path(LMUDataRoot()) / (dataset + '.tsv')
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or md5(str(path)) != self.DATASET_MD5[dataset]:
            download_file(self.DATASET_URL[dataset], str(path))
        if md5(str(path)) != self.DATASET_MD5[dataset]:
            raise ValueError('FRAMED TSV MD5 mismatch')
        self.data_path = str(path)
        return load(str(path))

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        images = self.dump_image(line)
        if len(images) != 1:
            raise ValueError('FRAMED requires exactly one image per test item')
        return [
            dict(type='text', value=common.system_prompt(), role='system'),
            dict(type='image', value=images[0], role='user'),
            dict(type='text', value=common.doc_to_text(line), role='user'),
        ]

    def dump_image(self, line):
        """Write the already-preprocessed JPEG bytes without a second JPEG encode."""
        import base64

        if 'image' not in line:
            return super().dump_image(line)
        content = base64.b64decode(line['image'], validate=True)
        root = Path(self.img_root)
        root.mkdir(parents=True, exist_ok=True)
        target = root / (str(line['pair_key']) + '.jpg')
        if not target.exists() or target.read_bytes() != content:
            target.write_bytes(content)
        return [str(target)]

    def evaluate(self, eval_file, **judge_kwargs):
        """Score raw predictions against canonical TSV gold, not a judge API."""
        predictions = load(eval_file)
        if not isinstance(predictions, pd.DataFrame):
            raise TypeError('FRAMED predictions must be a table with index and prediction columns')
        if not {'index', 'prediction'} <= set(predictions.columns):
            raise ValueError('FRAMED requires index and prediction columns')
        predicted = {str(row['index']): row['prediction'] for row in predictions.to_dict('records')}
        gold = {str(row['index']): row for row in self.data.to_dict('records')}
        if len(predicted) != len(predictions) or len(gold) != len(self.data):
            raise ValueError('Duplicate FRAMED index')
        if predicted.keys() != gold.keys():
            raise ValueError('FRAMED predictions must cover every test item exactly once')
        parsed = []
        for index, row in gold.items():
            row = dict(row)
            value = row['gold_is_propaganda']
            if isinstance(value, str):
                value = json.loads(value.lower())
            if not isinstance(value, bool):
                raise ValueError('Invalid gold_is_propaganda')
            row['gold_is_propaganda'] = value
            row['gold_technique_id'] = int(row['gold_technique_id'])
            parsed.append(common.process_results(row, [predicted[index]])[common.METRICS[0]])
        values = common.aggregate(parsed)
        result = pd.DataFrame([{column: values[metric] for metric, column in self.METRIC_COLUMNS.items()}])
        dump(result, get_intermediate_file_path(eval_file, '_score', 'csv'))
        return result
