"""Tests for the SLAKE bilingual medical VQA benchmark."""

import importlib.util
import json
import sys
import types
import zipfile
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image


@pytest.fixture()
def slake_env(monkeypatch, tmp_path):
    """Load real vlmeval.smp, ImageBaseDataset, YOrN_Extraction, RepeatedDataset, and SLAKE."""
    repo = Path(__file__).resolve().parents[1]
    lmu_dir = tmp_path / 'LMUData'
    lmu_dir.mkdir()
    monkeypatch.setenv('LMUData', str(lmu_dir))

    vlmeval_pkg = types.ModuleType('vlmeval')
    vlmeval_pkg.__path__ = [str(repo / 'vlmeval')]
    monkeypatch.setitem(sys.modules, 'vlmeval', vlmeval_pkg)

    ds_pkg = types.ModuleType('vlmeval.dataset')
    ds_pkg.__path__ = [str(repo / 'vlmeval' / 'dataset')]
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset', ds_pkg)

    for mod_name in list(sys.modules):
        if mod_name.startswith(('vlmeval.smp', 'vlmeval.dataset.')):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)

    import vlmeval.smp as smp
    from vlmeval.dataset.utils.repeat import RepeatedDataset
    from vlmeval.dataset.utils.yorn import YOrN_Extraction

    spec = importlib.util.spec_from_file_location('vlmeval.dataset.slake', repo / 'vlmeval' / 'dataset' / 'slake.py')
    slake_mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset.slake', slake_mod)
    spec.loader.exec_module(slake_mod)
    return slake_mod, smp, RepeatedDataset, YOrN_Extraction, tmp_path


def _make_jpeg_bytes(color):
    buf = BytesIO()
    Image.new('RGB', (8, 8), color=color).save(buf, format='JPEG')
    return buf.getvalue()


def _make_sample_release(tmp_path):
    records = [
        {
            'qid': 11934,
            'img_id': 102,
            'img_name': 'xmlab102/source.jpg',
            'question': 'What modality is used to take this image?',
            'answer': 'CT',
            'q_lang': 'en',
            'location': 'Lung',
            'modality': 'CT',
            'answer_type': 'OPEN',
            'content_type': 'Modality',
        },
        {
            'qid': 11935,
            'img_id': 102,
            'img_name': 'xmlab102/source.jpg',
            'question': 'Does the picture contain liver?',
            'answer': 'No',
            'q_lang': 'en',
            'location': 'Lung',
            'modality': 'CT',
            'answer_type': 'CLOSED',
            'content_type': 'Organ',
        },
        {
            'qid': 12770,
            'img_id': 103,
            'img_name': 'xmlab103/source.jpg',
            'question': 'What diseases are included in the picture?',
            'answer': 'None',
            'q_lang': 'en',
            'location': 'Chest',
            'modality': 'X-Ray',
            'answer_type': 'OPEN',
            'content_type': 'Abnormality',
        },
        {
            'qid': 13032,
            'img_id': 104,
            'img_name': 'xmlab104/source.jpg',
            'question': '图中存在异常吗?',
            'answer': '存在',
            'q_lang': 'zh',
            'location': 'Abdomen',
            'modality': 'MRI',
            'answer_type': 'CLOSED',
            'content_type': 'Abnormality',
        },
        {
            'qid': 13033,
            'img_id': 104,
            'img_name': 'xmlab104/source.jpg',
            'question': '异常在哪里?',
            'answer': '左肺, 右侧',
            'q_lang': 'zh',
            'location': 'Lung',
            'modality': 'MRI',
            'answer_type': 'OPEN',
            'content_type': 'Position',
        },
    ]
    test_json = tmp_path / 'test.json'
    test_json.write_text(json.dumps(records, ensure_ascii=False), encoding='utf-8')
    imgs_zip = tmp_path / 'imgs.zip'
    with zipfile.ZipFile(imgs_zip, 'w') as zf:
        zf.writestr('imgs/xmlab102/source.jpg', _make_jpeg_bytes('red'))
        zf.writestr('imgs/xmlab103/source.jpg', _make_jpeg_bytes('green'))
        zf.writestr('imgs/xmlab104/source.jpg', _make_jpeg_bytes('blue'))
    return {'test.json': str(test_json), 'imgs.zip': str(imgs_zip)}


def test_registration_and_metadata(slake_env):
    slake_mod, _, _, _, _ = slake_env
    cls = slake_mod.SLAKE
    assert cls.TYPE == 'VQA'
    assert cls.MODALITY == 'IMAGE'
    assert cls.force_use_dataset_prompt is True
    assert cls.PASS_K_HIT_COL == 'hit'
    assert cls.supported_datasets() == ['SLAKE', 'SLAKE_EN', 'SLAKE_ZH', 'SLAKE_VAL', 'SLAKE_VAL_EN', 'SLAKE_VAL_ZH']
    init_path = Path(__file__).resolve().parents[1] / 'vlmeval' / 'dataset' / '__init__.py'
    init_text = init_path.read_text(encoding='utf-8')
    assert 'from .slake import SLAKE' in init_text
    assert 'SLAKE,' in init_text


@pytest.mark.parametrize(
    'text, question, expected',
    [
        (' Yes. ', '', 'yes'),
        ('是的。', '', 'yes'),
        ('不', '', 'no'),
        ('不包含', '', 'no'),
        ('不可以', '', 'no'),
        ('存在', '', 'yes'),
        ('不存在', '', 'no'),
        ('健康', '', 'yes'),
        ('不正常', '这张图片看起来正常吗?', 'no'),
        ('不健康', '肝脏是健康的吗?', 'no'),
        ('健康', '肝脏是不健康的吗?', 'no'),
        ('不健康', '肝脏是不健康的吗?', 'yes'),
        ('无异常', '这张图片看起来正常吗?', 'yes'),
        ('没有异常', '这张图片看起来正常吗?', 'yes'),
        ('无异常', '图片里是否存在异常?', 'no'),
        ('未见异常', '图片里是否存在异常?', 'no'),
        ('未见异常', '图中病人是否有肝癌?', 'no'),
        ('无异常', '图中病人患有脑瘤吗?', 'no'),
        (2.0, '', '2'),
        ('正常', '肺是异常的吗?', 'no'),
        ('异常', '肺是异常的吗?', 'yes'),
        ('都是', '肺或者心脏哪个是异常的?', '都是'),
        ('The Left Kidney.', '', 'left kidney'),
        ('Left Lung, Right', '', 'left lung right'),
        ('CT (computed tomography)', '', 'ct'),
        ('胸腔（肺部）', '', '胸腔'),
        ('(CT)', '', 'ct'),
        (' (ct). ', '', 'ct'),
        ('（肺）。', '', '肺'),
        ('(CT) (MRI)', '', ''),
        ('X-Ray', '', 'xray'),
        ('x ray', '', 'xray'),
        ('<think>Look at the ribs.</think>\nX-ray', '', 'xray'),
        ('<think>Yes</think>   ', '', ''),
        (r'The modality is \boxed{\text{CT}}.', '', 'ct'),
        (r'\boxed{\textbf{CT}}', '', 'ct'),
    ],
)
def test_normalize_answer(slake_env, text, question, expected):
    slake_mod, _, _, _, _ = slake_env
    assert slake_mod.normalize_answer(text, question) == expected


@pytest.mark.parametrize(
    'question, answer, prediction, expected_hit',
    [
        # Plain English yes/no replies
        ('Does the picture contain liver?', 'Yes', 'Yes it does.', 1.0),
        ('Is the lung abnormal?', 'Yes', 'Yes the lung is abnormal', 1.0),
        ('Does the picture contain liver?', 'Yes', 'The answer is yes because the liver is visible.', 1.0),
        ('Does the picture contain liver?', 'Yes', 'It is yes', 1.0),
        ('Does the picture contain tumor?', 'No', 'No it does not', 1.0),
        ('Does the picture contain tumor?', 'No', 'No there is no tumor', 1.0),
        ('Does the picture contain tumor?', 'No', 'There is no tumor in the image.', 1.0),
        ('Does the picture contain liver?', 'Yes', 'Yes, the liver is visible.', 1.0),
        ('Does the picture contain liver?', 'No', 'No. The scan shows only lung.', 1.0),
        ('Does the picture contain liver?', 'Yes', 'Final Answer: Yes.', 1.0),
        # Markdown emphasis and common formatting wrappers
        ('Does the picture contain liver?', 'Yes', '**Yes**', 1.0),
        ('Does the picture contain liver?', 'No', '**Yes**', 0.0),
        ('Does the picture contain liver?', 'Yes', '*Yes*', 1.0),
        ('Does the picture contain liver?', 'No', '**No**', 1.0),
        ('Does the picture contain liver?', 'No', '*No*', 1.0),
        ('Does the picture contain liver?', 'Yes', '**Answer: Yes**', 1.0),
        ('Does the picture contain liver?', 'Yes', '__Yes__', 1.0),
        ('Does the picture contain liver?', 'Yes', '`Yes`', 1.0),
        ('Does the picture contain liver?', 'Yes', '"Yes"', 1.0),
        ('Does the picture contain liver?', 'Yes', '### Yes', 1.0),
        ('Does the picture contain liver?', 'Yes', '- Yes', 1.0),
        ('Does the picture contain liver?', 'Yes', 'Yes!', 1.0),
        ('Does the picture contain liver?', 'Yes', 'YES', 1.0),
        ('Does the picture contain liver?', 'Yes', '**Yes** and **no**', 0.0),
        ('Does the picture contain liver?', 'No', '**No**te: the scan is blurry.', 0.0),
        # Toolkit YOrN_Extraction semantics: both words or neither -> 0; "No one can tell" -> no
        ('Does the picture contain liver?', 'No', 'No one can tell from this scan.', 1.0),
        ('Does the picture contain liver?', 'Yes', 'No one can tell from this scan.', 0.0),
        ('Does the picture contain liver?', 'Yes', 'Yes and no', 0.0),
        ('Does the picture contain liver?', 'Yes', 'Yes/No', 0.0),
        ('Does the picture contain liver?', 'Yes', '(Yes) (No)', 0.0),
        ('Does the picture contain liver?', 'Yes', 'Yes, there is no tumor.', 0.0),
        ('Does the picture contain liver?', 'No', 'I cannot tell', 0.0),
        ('Does the picture contain liver?', 'No', 'I cannot tell.', 0.0),
        ('Does the picture contain liver?', 'Yes', '', 0.0),
        ('Does the picture contain liver?', 'No', None, 0.0),
        ('Does the picture contain liver?', 'No', float('nan'), 0.0),
        # Thinking and boxed wrappers stripped before YOrN_Extraction
        ('Does the picture contain liver?', 'Yes', '<think>Maybe no.</think>\nYes it does.', 1.0),
        ('Does the picture contain liver?', 'Yes', '<think>Yes</think>   ', 0.0),
        ('Does the picture contain liver?', 'Yes', r'Not sure, maybe no. \boxed{\text{Yes}}', 1.0),
        ('Does the picture contain liver?', 'No', r'The answer is \boxed{No}.', 1.0),
        # Non-yes/no closed questions
        ('Which organ is abnormal, heart or lung?', 'Lung', 'The lung', 1.0),
        ('Which organ is abnormal, heart or lung?', 'Lung', 'Heart', 0.0),
        ('肺或者心脏哪个是异常的?', '都是', '都是', 1.0),
        # Chinese yes/no plain replies and question-polarity handling (正常 / 异常 / 健康)
        ('图中有肝脏吗?', '有', '有肝脏', 1.0),
        ('这是CT图像吗?', '不是', '不', 1.0),
        ('这是CT图像吗?', '不是', '不是，这是MRI图像。', 1.0),
        ('这是CT图像吗?', '不是', '这是MRI图像。', 0.0),
        ('在这张图片中,右下肺可以观察到肺不张吗?', '可以', '是的，右下肺可以观察到肺不张。', 1.0),
        ('肺是异常的吗?', '是的', '异常，可见结节。', 1.0),
        ('肺是异常的吗?', '是的', '正常', 0.0),
        ('肺是异常的吗?', '不是', '肺是正常的。', 1.0),
        ('脾脏是否存在异常?', '否', '正常，未见明显异常。', 1.0),
        ('脾脏是否存在异常?', '否', '没有异常。', 1.0),
        ('这张图片看起来正常吗?', '是的', '未见异常。', 1.0),
        ('这张图片看起来正常吗?', '不是', '图片有异常。', 1.0),
        ('脾脏是否存在异常?', '否', '异常', 0.0),
        ('这张图片看起来正常吗?', '不正常', '不是', 1.0),
        ('肝脏是不健康的吗?', '不是', '健康', 1.0),
        ('肝脏是健康的吗?', '不是', '不健康。', 1.0),
        ('图中病人是否有肝癌?', '没有', '未见异常。', 1.0),
        ('图片中包含肝脏吗?', '不包含', '不包含肝脏。', 1.0),
        ('图中存在异常吗?', '存在', '是的', 1.0),
        ('肝脏是健康的吗?', '健康', '是的', 1.0),
        ('图中有肝脏吗?', '有', '<think>没有肝脏</think>\n有肝脏', 1.0),
        ('这是CT图像吗?', '不是', r'推理过程略。\boxed{不}', 1.0),
        ('这是CT图像吗?', '是的', '**是的**', 1.0),
        ('图中病人是否有肝癌?', '没有', '**没有**', 1.0),
        # Chinese ambiguous or no-polarity replies -> 0
        ('图片中包含肝脏吗?', '包含', '是否包含肝脏不确定', 0.0),
        ('这是CT图像吗?', '不是', '是不是CT不确定', 0.0),
        ('这张图片看起来正常吗?', '是的', '正常或不正常', 0.0),
        ('肺是异常的吗?', '是的', '正常或异常', 0.0),
        ('图中有肝脏吗?', '有', '不，图中有肝脏。', 0.0),
        ('图中有肝脏吗?', '没有', '不确定', 0.0),
        ('图中有肝脏吗?', '没有', '无法判断', 0.0),
    ],
)
def test_score_closed(slake_env, question, answer, prediction, expected_hit):
    slake_mod, _, _, _, _ = slake_env
    hit, recall, _, _ = slake_mod.score_sample(prediction, answer, 'CLOSED', question)
    assert hit == expected_hit
    assert recall == expected_hit


@pytest.mark.parametrize(
    'reply',
    [
        'Yes',
        'No',
        'yes.',
        'NO!',
        '(Yes)',
        'Yes it does.',
        'Yes the lung is abnormal',
        'The answer is yes because the liver is visible.',
        'It is yes',
        'No it does not',
        'No there is no tumor',
        'There is no tumor in the image.',
        'No one can tell from this scan.',
        'Yes, the liver is visible.',
        'No. The scan shows only lung.',
        'Final Answer: Yes.',
        'Yes? Maybe not.',
        'No. 2 is the lung',
        'Yes and no',
        'Yes/No',
        '(Yes) (No)',
        'Yes, there is no tumor.',
        'I cannot tell.',
        'The scan shows a lung.',
        'I know the organ is liver.',
        'The eyes look clear.',
        '',
        '   ',
    ],
)
def test_english_closed_matches_yorn_extraction(slake_env, reply):
    slake_mod, _, _, YOrN_Extraction, _ = slake_env
    toolkit_res = YOrN_Extraction(reply)
    expected = '' if toolkit_res == 'Unknown' else toolkit_res.lower()
    assert slake_mod.extract_yes_no(reply) == expected
    for gold in ('Yes', 'No'):
        hit, recall, pred_norm, gt_norm = slake_mod.score_sample(reply, gold, 'CLOSED',
                                                                 'Does the picture contain liver?')
        assert gt_norm == gold.lower()
        assert pred_norm == expected
        assert hit == float(expected == gold.lower())
        assert recall == hit


@pytest.mark.parametrize(
    'answer, prediction, expected_hit, expected_recall',
    [
        ('Right upper lobe', 'right upper lobe', 1.0, 1.0),
        ('Right upper lobe', 'the right lobe', 0.0, 2 / 3),
        ('Brain Edema, Brain Tumor', 'brain', 0.0, 0.25),
        ('None', 'None', 1.0, 1.0),
        ('None', '', 0.0, 0.0),
        ('无', '无', 1.0, 1.0),
        ('无', '无疾病', 0.0, 1.0),
        ('无', '不是', 0.0, 0.0),
        ('左肺, 右侧', '左肺', 0.0, 0.5),
        ('胸腔', '胸腔（肺部）', 1.0, 1.0),
    ],
)
def test_score_open(slake_env, answer, prediction, expected_hit, expected_recall):
    slake_mod, _, _, _, _ = slake_env
    hit, recall, _, _ = slake_mod.score_sample(prediction, answer, 'OPEN', '')
    assert hit == expected_hit
    assert recall == pytest.approx(expected_recall)


def test_load_prompt_stub_model_and_evaluate(slake_env, monkeypatch):
    slake_mod, smp, RepeatedDataset, _, tmp_path = slake_env
    files = _make_sample_release(tmp_path)
    downloads = []

    def fake_download(self, filename):
        downloads.append(filename)
        return files[filename]

    monkeypatch.setattr(slake_mod.SLAKE, '_download', fake_download)

    ds_all = slake_mod.SLAKE('SLAKE')
    assert len(ds_all) == 5
    assert downloads == ['test.json', 'imgs.zip']

    # Second load reuses cached images and skips imgs.zip download.
    downloads.clear()
    ds_en = slake_mod.SLAKE('SLAKE_EN')
    assert len(ds_en) == 3
    assert downloads == ['test.json']
    ds_zh = slake_mod.SLAKE('SLAKE_ZH')
    assert len(ds_zh) == 2

    # Prompts match language and point to extracted images on disk.
    en_msg = ds_all.build_prompt(0)
    assert en_msg[0]['type'] == 'image' and Path(en_msg[0]['value']).is_file()
    assert en_msg[1]['value'].endswith(slake_mod.EN_PROMPT_SUFFIX)
    zh_msg = ds_all.build_prompt(3)
    assert zh_msg[0]['type'] == 'image' and Path(zh_msg[0]['value']).is_file()
    assert zh_msg[1]['value'].endswith(slake_mod.ZH_PROMPT_SUFFIX)

    # Stub model inference + evaluation across both .xlsx and .tsv formats (preserving literal "None").
    stub_replies = {
        11934: 'CT (computed tomography)',
        11935: 'No, only the lung is visible.',
        12770: 'None',
        13032: '异常',
        13033: '左肺',
    }

    class StubModel:

        def generate(self, msgs):
            assert msgs[0]['type'] == 'image' and Path(msgs[0]['value']).is_file()
            text = msgs[1]['value']
            for idx, q in zip(ds_all.data['index'], ds_all.data['question']):
                if text.startswith(q):
                    return stub_replies[idx]
            raise AssertionError(f'Unexpected prompt: {text}')

    model = StubModel()
    preds = [model.generate(ds_all.build_prompt(i)) for i in range(len(ds_all))]
    pred_df = ds_all.data.copy()
    pred_df['prediction'] = preds

    for ext in ('xlsx', 'tsv'):
        eval_file = tmp_path / f'StubModel_SLAKE.{ext}'
        smp.dump(pred_df, str(eval_file))
        summary = ds_all.evaluate(str(eval_file)).set_index('Category')

        assert summary.loc['Overall', 'N'] == 5
        assert summary.loc['Overall', 'Accuracy'] == pytest.approx(80.0)
        assert summary.loc['Overall', 'Recall'] == pytest.approx(90.0)
        assert summary.loc['Closed', 'Accuracy'] == pytest.approx(100.0)
        assert summary.loc['Open', 'Accuracy'] == pytest.approx(200.0 / 3.0)
        assert summary.loc['Open', 'Recall'] == pytest.approx(250.0 / 3.0)
        assert summary.loc['Language: en', 'Accuracy'] == pytest.approx(100.0)
        assert summary.loc['Language: zh', 'Accuracy'] == pytest.approx(50.0)
        assert summary.loc['Modality: CT', 'Accuracy'] == pytest.approx(100.0)
        assert summary.loc['Content: Abnormality', 'Accuracy'] == pytest.approx(100.0)

        primary = slake_mod.SLAKE.report_primary_metric(summary.reset_index())
        assert primary == {'Category=Overall|Accuracy': pytest.approx(80.0)}

    # Minimal prediction file (index + prediction only) aligns metadata, and EVAL_FORMAT=json is honored.
    monkeypatch.setenv('EVAL_FORMAT', 'json')
    min_df = pd.DataFrame({'index': [float(i) for i in ds_all.data['index']], 'prediction': preds})
    min_file = tmp_path / 'StubModel_SLAKE_min.xlsx'
    smp.dump(min_df, str(min_file))
    min_summary = ds_all.evaluate(str(min_file)).set_index('Category')
    assert min_summary.loc['Overall', 'Accuracy'] == pytest.approx(80.0)
    assert (tmp_path / 'StubModel_SLAKE_min_acc.json').is_file()
    monkeypatch.delenv('EVAL_FORMAT', raising=False)

    # RepeatedDataset (--n-runs 2) averages metrics across runs and writes aligned per-sample hits.
    repeated = RepeatedDataset(ds_en, n_runs=2)
    rep_df = repeated.data.copy()
    rep_df['prediction'] = ['CT', 'MRI', 'No', 'No', 'None', 'None']
    rep_file = tmp_path / 'StubModel_SLAKE_EN_rep.xlsx'
    smp.dump(rep_df, str(rep_file))
    rep_res = repeated.evaluate(str(rep_file)).set_index('Category')
    assert rep_res.loc['Overall', 'Accuracy'] == pytest.approx((100.0 + 200.0 / 3.0) / 2.0)
    detail_csv = tmp_path / 'StubModel_SLAKE_EN_rep_results.csv'
    detail_df = pd.read_csv(detail_csv)
    assert len(detail_df) == 6
    assert set(detail_df['sample_id']) == {0, 1}
    assert detail_df.groupby('orig_index')['hit'].max().mean() == pytest.approx(1.0)
    assert detail_df.groupby('orig_index')['hit'].min().mean() == pytest.approx(2.0 / 3.0)


def test_prepare_images_rejects_path_traversal(slake_env):
    slake_mod, _, _, _, tmp_path = slake_env
    ds = slake_mod.SLAKE.__new__(slake_mod.SLAKE)
    ds.img_root = str(tmp_path / 'images')
    with pytest.raises(ValueError, match='escapes cache directory'):
        ds._prepare_images(['../outside.jpg'])
