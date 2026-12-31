"""TabMWP test split with image-only table context."""

import re
import string
from pathlib import Path

import pandas as pd

from vlmeval.smp import dump, get_intermediate_file_path, load, load_prediction_file
from .image_base import ImageBaseDataset


class TabMWP(ImageBaseDataset):
    """Table math word problems from https://github.com/lupantech/PromptPG."""

    TYPE = 'VQA'
    force_use_dataset_prompt = True
    PASS_K_HIT_COL = 'hit'

    @classmethod
    def supported_datasets(cls):
        return ['TabMWP']

    def load_data(self, dataset):
        root = Path(self.img_root)
        path = root / 'problems_test.json'
        if not path.is_file():
            raise FileNotFoundError(f'Missing {path}. See docs/en/TabMWP.md for the official data layout.')

        rows = []
        for pid, item in load(str(path)).items():
            question = item['question']
            unit = item['unit'] or ''
            if unit:
                question += f' (Unit: {unit})'
            choices = item['choices'] or []
            if choices:
                options = '\n'.join(f'({string.ascii_uppercase[i]}) {choice}' for i, choice in enumerate(choices))
                question += f'\nOptions:\n{options}\nAnswer with only the option letter.'
            elif re.search(r'\bwhat percent(?:age)?\b', item['question'], re.I):
                question += '\nAnswer with only the final percentage, including the % sign.'
            else:
                question += '\nAnswer with only the final number or fraction.'

            rows.append({
                'index': int(pid),
                'image_path': str(root / 'tables' / f'{int(pid)}.png'),
                'question': question,
                'choices': choices,
                'unit': unit,
                'answer': item['answer'],
                'category': item['ques_type'],
                'ans_type': item['ans_type'],
                'grade': item['grade'],
            })
        return pd.DataFrame(rows)

    def build_prompt(self, line):
        messages = super().build_prompt(line)
        image = messages[0]['value']
        if not Path(image).is_file():
            raise FileNotFoundError(f'Missing TabMWP table image: {image}')
        return messages

    @staticmethod
    def _number(text, unit):
        # PromptPG compares fractions and decimals rounded to three places.
        text = text.replace('−', '-').rstrip('.,').strip()
        if unit and text.endswith(unit):
            text = text[:-len(unit)].strip()
        if text.startswith('$'):
            text = text[1:].removesuffix('$').strip()
        text = re.sub(r'\\frac\{(-?\d+)\}\{(\d+)\}', r'\1/\2', text)
        number = r'(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+'
        if not re.fullmatch(rf'[+-]?(?:{number})(?:/(?:{number}))?', text):
            return text
        numerator, _, denominator = text.replace(',', '').partition('/')
        divisor = float(denominator or '1')
        if divisor:
            return round(float(numerator) / divisor, 3)
        return None

    @classmethod
    def _correct(cls, row):
        text = str(row['prediction']).strip()
        text = re.sub(r'^(?:the (?:final )?answer is |(?:final )?answer:\s*)', '', text, flags=re.I)
        choices = row['choices']
        if choices:
            answer = row['answer'].casefold()
            text = text.casefold()
            # A copied option such as "(B) Friday" must agree in both label and text.
            option = re.fullmatch(r'\(([a-z])\)\s+(.+)', text)
            if option:
                if option[2] not in (answer, answer + '.'):
                    return False
                text = option[1]
            match = re.fullmatch(r'(?:\(([a-z])\)|([a-z]))\.?', text)
            if match:
                i = ord(match[1] or match[2]) - ord('a')
                return i < len(choices) and choices[i].casefold() == answer
            return text in (answer, answer + '.')
        value = cls._number(text, row['unit'])
        return value is not None and value == cls._number(row['answer'], row['unit'])

    def evaluate(self, eval_file, **judge_kwargs):
        predictions = load_prediction_file(eval_file).set_index('index')['prediction']
        if predictions.empty or not predictions.index.is_unique:
            raise ValueError('Expected nonempty TabMWP predictions with unique problem IDs.')
        data = self.data.set_index('index').loc[predictions.index].copy()
        data['prediction'] = predictions
        data['hit'] = data.apply(self._correct, axis=1)

        # Use the same breakdowns as PromptPG's evaluate_acc.py.
        scores = {'Overall': data['hit'].mean()}
        for column in ('category', 'ans_type'):
            scores.update(data.groupby(column)['hit'].mean().to_dict())
        for lo, hi in [(1, 6), (7, 8)]:
            selected = data['grade'].between(lo, hi)
            if selected.any():
                scores[f'grade_{lo}_{hi}'] = data.loc[selected, 'hit'].mean()
        result = pd.DataFrame([scores]) * 100
        dump(data.reset_index(), get_intermediate_file_path(eval_file, '_results'))
        dump(result, get_intermediate_file_path(eval_file, '_acc', 'csv'))
        return result
