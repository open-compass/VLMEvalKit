"""Offline contracts; no model, judge, dotenv loading, or network access."""

import ast
import base64
import importlib.util
import json
import math
import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from offline import disable_network, load_adapter  # noqa: E402

disable_network()
FRAMED = load_adapter()
from build_tsv import prepare_jpeg  # noqa: E402

from vlmeval.dataset.framed import common  # noqa: E402


def doc(test='T1', pair='text_1', prop=True, tid=1, index=0):
    return dict(index=index,
                item_id=test + '_' + pair,
                id=pair,
                pair_key=pair,
                source_uid='A/example',
                test=test,
                caption='none' if test == 'T1' else 'A person stands outdoors.',
                gold_is_propaganda=prop,
                gold_technique_id=tid,
                gold_evidence_sources=['image'] if prop else ['none'])


def response(prop=True, tid=1, source='image'):
    return json.dumps(
        dict(is_propaganda=prop,
             technique_id=tid,
             evidence_source=source,
             evidence_span='',
             evidence_region='',
             reasoning=''))


def record(d, raw):
    return common.process_results(d, [raw])[common.METRICS[0]]


@pytest.mark.parametrize(('remove', 'expected'), [('reasoning', 'ok_missing_optional'),
                                                  ('evidence_source', 'invalid_json')])
def test_required_optional(remove, expected):
    value = json.loads(response())
    value.pop(remove)
    assert record(doc(), json.dumps(value))['status'] == expected


def test_thinking_stripped_and_optional_warning_valid():
    assert record(doc(), '<think>hidden</think>```json\n' + response(source='image_text') + '\n```')['status'] == 'ok'


def test_invalid_negative_f1():
    rows = [record(doc(), response()), record(doc(pair='negative', prop=False, tid=0), None)]
    assert common.aggregate(rows)['framed_t1_f1'] == pytest.approx(200 / 3)


def test_inconsistent_excluded_from_td_kept_in_miss_flip():
    rows = [record(doc(), response(tid=0)), record(doc('T2'), response(False, 0, 'none'))]
    assert math.isnan(common.aggregate(rows)['framed_td'])
    assert common.aggregate(rows)['framed_miss_flip'] == 100


def test_invalid_t2_denominators_and_caption_blame():
    rows = [record(doc(), response()), record(doc('T2'), '')]
    result = common.aggregate(rows)
    assert result['framed_miss_flip'] == 100 and result['framed_caption_blame'] == 0
    assert math.isnan(result['framed_td'])
    assert common.aggregate([record(doc('T2'), response(False, 0, 'both'))])['framed_caption_blame'] == 100


def test_technique_only_flip_and_pair_keys():
    rows = [
        record(doc('C1', 'p', False, 0), response(False, 0, 'none')),
        record(doc('C2', 'p', True, 1), response(False, 1, 'caption')),
        record(doc('C3', 'p', True, 9), response(True, 9, 'caption')),
        record(doc('C1', 'incomplete', False, 0), response(False, 0, 'none'))
    ]
    assert common.aggregate(rows)['framed_flip_accuracy'] == 100
    assert common.aggregate(rows)['framed_label_flip_accuracy'] == 0


def test_preprocessing_and_dump_preserve_exact_bytes(tmp_path):
    buffer = BytesIO()
    Image.new('RGBA', (3000, 1500), (80, 90, 100, 120)).save(buffer, format='PNG')
    content = prepare_jpeg(buffer.getvalue())
    with Image.open(BytesIO(content)) as image:
        assert image.size == (2048, 1024) and image.mode == 'RGB'
    small = BytesIO()
    Image.new('RGB', (16, 8)).save(small, format='PNG')
    assert Image.open(BytesIO(prepare_jpeg(small.getvalue()))).size == (16, 8)
    instance = object.__new__(FRAMED)
    instance.img_root = str(tmp_path)
    row = dict(doc(), image=base64.b64encode(content).decode('ascii'))
    path = Path(instance.dump_image(row)[0])
    assert path.read_bytes() == content
    messages = instance.build_prompt(row)
    assert [m['role'] for m in messages] == ['system', 'user', 'user']
    assert messages[0]['value'] == common.system_prompt()
    assert messages[2]['value'] == common.doc_to_text(row)
    assert FRAMED.force_use_dataset_prompt


def test_real_base_resolves_image_references(tmp_path, monkeypatch):
    from vlmeval.dataset import image_base

    image = BytesIO()
    Image.new('RGB', (16, 8)).save(image, format='PNG')
    content = prepare_jpeg(image.getvalue())
    rows = [dict(doc(index=0), image=base64.b64encode(content).decode('ascii')), dict(doc('T2', index=1), image='0')]
    monkeypatch.setattr(FRAMED, 'load_data', lambda self, dataset: pd.DataFrame(rows))
    monkeypatch.setattr(image_base, 'LMUDataRoot', lambda: str(tmp_path))
    instance = FRAMED()
    assert instance.data.iloc[0]['image'] == instance.data.iloc[1]['image']
    assert instance.build_prompt(0)[0]['value'] == common.system_prompt()


def test_local_tsv_load_validates_md5_without_localizing(tmp_path, monkeypatch):
    import hashlib

    import vlmeval.dataset.framed as module

    path = tmp_path / 'FRAMED.tsv'
    pd.DataFrame([doc()]).to_csv(path, sep='\t', index=False)
    digest = hashlib.md5(path.read_bytes()).hexdigest()
    monkeypatch.setattr(module, 'LMUDataRoot', lambda: str(tmp_path))
    monkeypatch.setattr(FRAMED, 'DATASET_MD5', {'FRAMED': digest})
    monkeypatch.setattr(module, 'download_file', lambda *args: pytest.fail('Unexpected download'))
    instance = object.__new__(FRAMED)
    assert len(instance.load_data('FRAMED')) == 1
    assert instance.data_path == str(path)


def test_changed_tsv_is_rejected_when_download_still_has_wrong_md5(tmp_path, monkeypatch):
    import vlmeval.dataset.framed as module

    (tmp_path / 'FRAMED.tsv').write_text('changed content', encoding='utf-8')
    monkeypatch.setattr(module, 'LMUDataRoot', lambda: str(tmp_path))
    monkeypatch.setattr(FRAMED, 'DATASET_MD5', {'FRAMED': '0' * 32})
    downloads = []
    monkeypatch.setattr(module, 'download_file', lambda *args: downloads.append(args))
    with pytest.raises(ValueError, match='MD5 mismatch'):
        object.__new__(FRAMED).load_data('FRAMED')
    assert len(downloads) == 1


def test_role_aware_api_preserves_system_prompt_without_api_call():
    spec = importlib.util.spec_from_file_location('framed_base_api_contract', HERE.parents[1] / 'api/base.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    turns = [
        dict(type='text', value=common.system_prompt(), role='system'),
        dict(type='image', value='example.jpg', role='user'),
        dict(type='text', value=common.doc_to_text(doc()), role='user')
    ]
    user, system = module.BaseAPI.preprocess_message_with_role(SimpleNamespace(system_prompt=None), turns)
    assert system == common.system_prompt()
    assert user == [dict(type='image', value='example.jpg'), dict(type='text', value=common.doc_to_text(doc()))]


def test_registry_contains_framed():
    tree = ast.parse((HERE.parent / '__init__.py').read_text(encoding='utf-8'))
    assert any(
        isinstance(n, ast.ImportFrom) and n.module == 'framed' and any(a.name == 'FRAMED' for a in n.names)
        for n in tree.body)
    images = next(
        n.value for n in tree.body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'IMAGE_DATASET' for t in n.targets))
    assert any(isinstance(n, ast.Name) and n.id == 'FRAMED' for n in images.elts)


def test_evaluate_uses_canonical_gold_not_result_gold(tmp_path):
    rows = [doc(index=0), doc('T2', index=1)]
    instance = object.__new__(FRAMED)
    instance.data = pd.DataFrame(rows)
    path = tmp_path / 'predictions.pkl'
    pd.DataFrame([
        dict(index=0, prediction=response(), gold_is_propaganda=False),
        dict(index=1, prediction=response(False, 0, 'none'), gold_is_propaganda=False)
    ]).to_pickle(path)
    scores = instance.evaluate(str(path)).iloc[0]
    assert scores['T1_q1_f1'] == scores['TD_valid'] == scores['miss_flip_rate'] == 100
    assert (tmp_path / 'predictions_score.csv').exists()


@pytest.mark.parametrize('indices', [[0], [0, 0], [0, 7]])
def test_evaluate_rejects_missing_duplicate_unknown_items(tmp_path, indices):
    instance = object.__new__(FRAMED)
    instance.data = pd.DataFrame([doc(index=0), doc('T2', index=1)])
    path = tmp_path / 'predictions.pkl'
    pd.DataFrame([dict(index=i, prediction=response()) for i in indices]).to_pickle(path)
    with pytest.raises(ValueError):
        instance.evaluate(str(path))
