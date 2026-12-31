"""Four-way caption selection on the What's Up controlled images."""

import hashlib
import random
import re
from pathlib import Path

import pandas as pd

from vlmeval.smp import dump, get_intermediate_file_path, load, load_prediction_file
from .image_mcq import ImageMCQDataset


class WhatsUp(ImageMCQDataset):
    """Controlled A and B from https://github.com/amitakamath/whatsup_vlms."""

    DEFAULT_JUDGE_MODEL = 'exact_matching'
    force_use_dataset_prompt = True
    PASS_K_HIT_COL = 'hit'
    SUBSETS = {
        'A': ('controlled_images', ('left_of', 'right_of', 'on', 'under')),
        'B': ('controlled_clevr', ('left_of', 'right_of', 'in-front_of', 'behind')),
    }

    @classmethod
    def supported_datasets(cls):
        return ['WhatsUp']

    def load_data(self, dataset):
        rows = []
        root = Path(self.img_root)
        for subset, (folder, relations) in self.SUBSETS.items():
            path = root / f'{folder}_dataset.json'
            if not path.is_file():
                raise FileNotFoundError(f'Missing {path}. See docs/en/WhatsUp.md for data preparation.')
            for item in load(str(path)):
                name = Path(item['image_path']).name
                subject, *middle, obj = Path(name).stem.split('_')
                relation = '_'.join(middle)
                captions = item['caption_options']
                if relation not in relations or len(captions) != 4 or len(set(captions)) != 4:
                    raise ValueError(f'Invalid WhatsUp example: {name}')

                # Source annotations put the correct caption first. Give all four
                # views of a pair the same ordering, independent of that label.
                pair = f'{subject}_{obj}'
                order = sorted(captions)
                random.Random(f'{subset}/{pair}').shuffle(order)
                # Cache by the image and displayed choices, independent of JSON row order.
                # Set bit 48 to exclude legacy row numbers while keeping 15 digits for Excel.
                key = '\0'.join((subset, name, *order)).encode('utf-8')
                digest = hashlib.blake2b(key, digest_size=6).digest()
                rows.append({
                    'index': (1 << 48) + int.from_bytes(digest, 'big'),
                    'category': subset,
                    'object_pair': pair,
                    'relation': relation,
                    'image_path': str(root / folder / name),
                    'question': 'Which caption best describes the image? Answer with only the option letter.',
                    **dict(zip('ABCD', order)),
                    'answer': 'ABCD'[order.index(captions[0])],
                })
        data = pd.DataFrame(rows)
        if not data['index'].is_unique:
            raise ValueError('Duplicate WhatsUp example index. Check the source annotations.')
        return data

    def build_prompt(self, line):
        messages = super().build_prompt(line)
        image = messages[0]['value']
        if not Path(image).is_file():
            raise FileNotFoundError(f'Missing {image}. Extract both WhatsUp image archives in {self.img_root}.')
        return messages

    @staticmethod
    def _choice(row):
        text = str(row['prediction']).strip().rstrip('.').strip()
        text = re.sub(r'^(?:the answer is |answer:\s*)', '', text, flags=re.I)
        match = re.fullmatch(r'(?:\(([A-D])\)|([A-D]))', text, re.I)
        if match:
            return (match[1] or match[2]).upper()
        # A copied option must match the full caption displayed beside that letter.
        text = text.casefold()
        for key in 'ABCD':
            if text in (row[key].casefold(), f'{key}. {row[key]}'.casefold()):
                return key
        return None

    @classmethod
    def report_primary_metric(cls, metrics):
        # The generic fallback can pick Category=A|Overall ahead of the macro average.
        key = 'Category=Overall|Overall'
        if isinstance(metrics, dict) and key in metrics:
            return {'Overall': metrics[key]}
        return super().report_primary_metric(metrics)

    def evaluate(self, eval_file, **judge_kwargs):
        predictions = load_prediction_file(eval_file).set_index('index')['prediction']
        if predictions.empty or not predictions.index.is_unique:
            raise ValueError('Expected nonempty WhatsUp predictions with unique indices.')
        if not predictions.index.isin(self.data['index']).all():
            raise ValueError('Unknown WhatsUp index. Regenerate predictions for the current annotations.')
        data = self.data.set_index('index').loc[predictions.index].copy()
        data['prediction'] = predictions
        data['choice'] = data.apply(self._choice, axis=1)
        data['hit'] = data['choice'] == data['answer']

        rows = []
        for subset, group in data.groupby('category'):
            views = group.pivot(index='object_pair', columns='relation', values='hit')
            relations = self.SUBSETS[subset][1]
            if set(views.columns) != set(relations) or views.isna().any().any():
                raise ValueError('WhatsUp requires all four views of each evaluated object pair.')
            views = views[list(relations)]
            horizontal = views.iloc[:, :2].all(axis=1)
            other = views.iloc[:, 2:].all(axis=1)
            rows.append({
                'Category': subset,
                'Overall': group['hit'].mean() * 100,
                'Pair': (horizontal.mean() + other.mean()) * 50,
                'Set': views.all(axis=1).mean() * 100,
            })

        # The paper macro-averages the two subsets, which differ in size.
        result = pd.DataFrame(rows).set_index('Category')
        result.loc['Overall'] = result.mean()
        result = result.reset_index()
        dump(data.reset_index(), get_intermediate_file_path(eval_file, '_results'))
        dump(result, get_intermediate_file_path(eval_file, '_acc', 'csv'))
        return result
