"""Offline checks for fixed histories, scoring and retries. No API key or TSV download needed."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd

from vlmeval.api.base import BaseAPI
from vlmeval.dataset.mmsnowball import MMSnowball
from vlmeval.dataset.utils.mmsnowball import judge_line, summarize_judgments
from vlmeval.inference import FAIL_MSG, get_generate_fn


class TestMMSnowball(unittest.TestCase):

    def setUp(self):
        self.ds = MMSnowball.__new__(MMSnowball)
        self.ds.dataset_name = 'MM-Snowball_TINY'
        self.ds.dump_image = Mock(return_value=['example.png'])
        self.ds.data = pd.DataFrame([
            dict(index=(d - 1) * 6 + t, sample_id=f'{d}_turn_{t}', dialogue_id=d, turn=t,
                 question=f'q{t}', answer='reference', prediction='prediction',
                 history=json.dumps([dict(question=f'q{i}', hallucinated_answer=f'wrong{i}') for i in range(1, t)]))
            for d in range(1, 5) for t in range(1, 7)
        ])

    def test_fixed_history(self):
        for t in range(1, 7):
            messages = self.ds.build_prompt(t - 1)
            self.assertEqual([m['role'] for m in messages], ['user', 'assistant'] * (t - 1) + ['user'])
            history = [dict(type='text', value=s) for i in range(1, t) for s in (f'q{i}', f'wrong{i}')]
            self.assertEqual([m['content'] for m in messages[:-1]], [[s] for s in history])
            self.assertEqual(messages[-1]['content'], [
                dict(type='image', value='example.png'), dict(type='text', value=f'q{t}')])

    def test_model_dispatch(self):
        model = SimpleNamespace(generate=Mock())
        self.assertIs(get_generate_fn(model, object()), model.generate)
        with self.assertRaises(NotImplementedError):
            get_generate_fn(model, self.ds)
        model.chat_inner = Mock(return_value='response')
        prompt = self.ds.build_prompt(5)
        self.assertEqual(get_generate_fn(model, self.ds)(prompt, self.ds.dataset_name), 'response')
        model.chat_inner.assert_called_once_with(prompt, dataset=self.ds.dataset_name)
        model.generate.assert_not_called()

    @patch('vlmeval.api.base.time.sleep')
    def test_retry_never_shortens_history(self, _sleep):
        calls = []

        class StubAPI(BaseAPI):
            is_api = True

            def generate_inner(self, inputs, **kwargs):
                calls.append((len(inputs), kwargs))
                inputs.pop(0)
                if len(calls) == 1:
                    raise RuntimeError('transient')
                return 0, 'ok', None

        api = StubAPI(retry=2, verbose=False, max_tokens=20, system_prompt='system')
        generate = get_generate_fn(api, self.ds)
        prompt = [dict(role=role, content='test') for role in ('user', 'assistant', 'user')]
        self.assertEqual(generate(prompt, self.ds.dataset_name), 'ok')
        self.assertEqual(calls, [(3, dict(max_tokens=20, system_prompt='system'))] * 2)
        api.generate_inner = Mock(return_value=(500, 'server error', None))
        self.assertEqual(generate(prompt, self.ds.dataset_name), FAIL_MSG)

    def test_strict_judge(self):
        judge = Mock()
        for raw, expected in [(' YES\n', 'yes'), ({'prediction': 'No'}, 'no'), ('yes.', None), (FAIL_MSG, None)]:
            judge.generate.return_value = raw
            self.assertEqual(judge_line(judge, 'prompt'), expected)

    def test_metrics(self):
        correct = {1: {1, 2, 3}, 2: {1, 2}, 3: {1, 2}, 4: {1, 3}, 5: {1, 4}, 6: {1, 2, 3, 4}}
        rows = self.ds.data.to_dict('records')
        for row in rows:
            row['judgment'] = 'yes' if row['dialogue_id'] in correct[row['turn']] else 'no'
        summary = summarize_judgments(rows, 4)
        self.assertAlmostEqual(summary['vfr_percent'], 100 / 3)
        self.assertEqual(summary['srs_percent'], 25)
        self.assertAlmostEqual(summary['Overall'], 275 / 6)
        for row in rows:
            if row['turn'] == 5:
                row['judgment'] = 'yes'
        self.assertLess(summarize_judgments(rows, 4)['vfr_percent'], 0)
        for row in rows:
            if row['turn'] == 1:
                row['judgment'] = 'no'
        self.assertIsNone(summarize_judgments(rows, 4)['Overall'])

    @patch('vlmeval.dataset.mmsnowball.build_judge')
    def test_invalid_inputs_are_not_judged(self, build):
        data = self.ds.data
        for invalid in (data.iloc[6:], pd.concat([data.iloc[1:], data.iloc[[1]]]),
                        data.assign(answer='changed'), data.assign(prediction=FAIL_MSG + ' timeout'),
                        data.assign(prediction=' ')):
            with patch('vlmeval.dataset.mmsnowball.load_prediction_file', return_value=invalid):
                with self.assertRaises(ValueError):
                    self.ds.evaluate('unused.tsv')
        build.assert_not_called()

    @patch('vlmeval.dataset.mmsnowball.build_judge')
    def test_cache_reuses_only_matching_valid_judgments(self, build):
        judge = build.return_value
        judge.generate.side_effect = ['yes.'] + ['yes'] * 23
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'eval.tsv')
            self.ds.data.to_csv(path, sep='\t', index=False)
            with self.assertRaises(RuntimeError):
                self.ds.evaluate(path, nproc=1, max_tokens=256)
            self.assertEqual(build.call_args.kwargs['max_tokens'], 256)
            judge.generate.side_effect = None
            judge.generate.return_value = 'yes'
            for _ in range(2):
                scores = self.ds.evaluate(path, nproc=1, max_tokens=256)
                self.assertEqual(scores.iloc[0]['Overall'], 100)
            self.assertEqual(judge.generate.call_count, 25)
            self.ds.data.loc[0, 'prediction'] = 'other'
            self.ds.data.to_csv(path, sep='\t', index=False)
            self.ds.evaluate(path, nproc=1, max_tokens=256)
            self.assertEqual(judge.generate.call_count, 26)
            self.ds.evaluate(path, nproc=1, max_tokens=512)
            self.assertEqual(judge.generate.call_count, 50)
