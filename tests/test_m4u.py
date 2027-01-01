"""Tests for the M4U multilingual STEM and healthcare MCQ benchmark."""

import importlib.util
import sys
import types
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image


@pytest.fixture()
def m4u_env(monkeypatch, tmp_path):
    """Load real vlmeval.smp, ImageBaseDataset, RepeatedDataset, and M4U."""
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

    spec = importlib.util.spec_from_file_location(
        'vlmeval.dataset.m4u',
        repo / 'vlmeval' / 'dataset' / 'm4u.py',
    )
    m4u_mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset.m4u', m4u_mod)
    spec.loader.exec_module(m4u_mod)
    return m4u_mod, smp, RepeatedDataset, tmp_path


def _make_image_bytes(color, fmt='JPEG'):
    buf = BytesIO()
    Image.new('RGB', (8, 8), color=color).save(buf, format=fmt)
    return buf.getvalue()


def _write_parquet(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_parquet(path, index=False)
    return str(path)


def _make_sample_release(tmp_path):
    img_red = _make_image_bytes('red', 'JPEG')
    img_green = _make_image_bytes('green', 'JPEG')
    img_blue = _make_image_bytes('blue', 'JPEG')
    img_yellow = _make_image_bytes('yellow', 'PNG')
    img_cyan = _make_image_bytes('cyan', 'JPEG')

    def wrap(raw):
        return {'bytes': raw, 'path': None}

    files = {}
    # M4U main splits (science / engineering / healthcare x en / zh / de)
    files[('M4U-Benchmark/M4U', 'data/healthcare_en-00000-of-00001.parquet')] = _write_parquet(
        tmp_path / 'main_healthcare_en.parquet',
        [
            {
                'image_type': ['Tables'],
                'image_files': [wrap(img_red)],
                'question': '<image_1> What is the relative risk of tuberculosis?',
                'options': ['0.05', '0.5', '2.0', '10.0', '20.0'],
                'answer': 'E',
                'discipline': 'Epidemiology',
                'subfield': 'public_health',
                'field': 'healthcare',
                'answer_index': 4,
                'language': 'en',
                'image_caption': ['table'],
                'cross_lingual': True,
            },
            {
                'image_type': ['Medical Images', 'Medical Images'],
                'image_files': [wrap(img_green), wrap(img_blue)],
                'question': 'Compare <image_1> and <image_2>. Which conclusion is correct?',
                'options': ['First is higher', 'Second is higher', 'Equal', 'Cannot be determined'],
                'answer': 'D',
                'discipline': 'Public Health',
                'subfield': 'public_health',
                'field': 'healthcare',
                'answer_index': 3,
                'language': 'en',
                'image_caption': ['a', 'b'],
                'cross_lingual': False,
            },
        ],
    )
    files[('M4U-Benchmark/M4U', 'data/healthcare_zh-00000-of-00001.parquet')] = _write_parquet(
        tmp_path / 'main_healthcare_zh.parquet',
        [
            {
                'image_type': ['Tables'],
                'image_files': [wrap(img_red)],  # duplicate bytes across language splits
                'question': '<image_1> 肺结核的相对危险度是多少?',
                'options': ['0.05', '0.5', '2.0', '10.0', '20.0'],
                'answer': 'E',
                'discipline': 'Epidemiology',
                'subfield': 'public_health',
                'field': 'healthcare',
                'answer_index': 4,
                'language': 'zh',
                'image_caption': ['table'],
                'cross_lingual': False,
            },
        ],
    )
    files[('M4U-Benchmark/M4U', 'data/healthcare_de-00000-of-00001.parquet')] = _write_parquet(
        tmp_path / 'main_healthcare_de.parquet',
        [
            {
                'image_type': ['Medical Images', 'Medical Images', 'Medical Images', 'Medical Images'],
                'image_files': [wrap(img_red), wrap(img_green),
                                wrap(img_blue), wrap(img_yellow)],
                'question': 'Welches Bild zeigt das korrekte Kondensationsmittel?',
                'options': ['<image_1>', '<image_2>', '<image_3>', '<image_4>'],
                'answer': 'A',
                'discipline': 'Pharmacy',
                'subfield': 'pharmacy',
                'field': 'healthcare',
                'answer_index': 0,
                'language': 'de',
                'image_caption': ['a', 'b', 'c', 'd'],
                'cross_lingual': True,
            },
        ],
    )
    files[('M4U-Benchmark/M4U', 'data/science_en-00000-of-00001.parquet')] = _write_parquet(
        tmp_path / 'main_science_en.parquet',
        [
            {
                'image_type': ['Chemical Structures'],
                'image_files': [wrap(img_cyan)],
                'question': 'Identify the functional group shown in <image_1>.',
                'options': ['Alcohol', 'Ketone', 'Aldehyde', 'Amine', 'Ester', 'Ether'],
                'answer': 'F',
                'discipline': 'Organic Chemistry',
                'subfield': 'chemistry',
                'field': 'science',
                'answer_index': 5,
                'language': 'en',
                'image_caption': ['mol'],
                'cross_lingual': False,
            },
        ],
    )
    files[('M4U-Benchmark/M4U', 'data/engineering_en-00000-of-00001.parquet')] = _write_parquet(
        tmp_path / 'main_engineering_en.parquet',
        [
            {
                'image_type': ['diagrams'],
                'image_files': [wrap(img_green)],
                'question': 'Is the circuit in <image_1> stable?',
                'options': ['Yes', 'No'],
                'answer': 'B',
                'discipline': 'Circuits',
                'subfield': 'electronics',
                'field': 'engineering',
                'answer_index': 1,
                'language': 'en',
                'image_caption': ['circuit'],
                'cross_lingual': False,
            },
        ],
    )

    # M4U-mini Arabic split with a missing <image_1> tag (mirrors real science_ar row 39)
    files[('M4U-Benchmark/M4U-mini', 'data/science_ar-00000-of-00001.parquet')] = _write_parquet(
        tmp_path / 'mini_science_ar.parquet',
        [
            {
                'image_type': ['diagrams'],
                'image_files': [wrap(img_cyan)],
                'question': 'أي من العبارات التالية صحيحة كما هو موضح في الصورة؟',
                'options': ['أول', 'ثاني', 'ثالث', 'رابع'],
                'answer': 'C',
                'discipline': 'Optics',
                'subfield': 'physics',
                'field': 'science',
                'answer_index': 2,
                'language': 'ar',
                'image_caption': ['optics'],
                'cross_lingual': False,
            },
        ],
    )
    files[('M4U-Benchmark/M4U-mini', 'data/engineering_ar-00000-of-00001.parquet')] = _write_parquet(
        tmp_path / 'mini_engineering_ar.parquet',
        [
            {
                'image_type': ['diagrams'],
                'image_files': [wrap(img_red)],
                'question': '<image_1> ما هو الخيار الصحيح؟',
                'options': ['10', '20', '30', '40'],
                'answer': 'B',
                'discipline': 'Mechanics',
                'subfield': 'mechanical_engineering',
                'field': 'engineering',
                'answer_index': 1,
                'language': 'ar',
                'image_caption': ['mech'],
                'cross_lingual': True,
            },
        ],
    )
    files[('M4U-Benchmark/M4U-mini', 'data/healthcare_ar-00000-of-00001.parquet')] = _write_parquet(
        tmp_path / 'mini_healthcare_ar.parquet',
        [
            {
                'image_type': ['Medical Images'],
                'image_files': [wrap(img_blue)],
                'question': '<image_1> ما هو التشخيص؟',
                'options': ['أ', 'ب', 'ج', 'د'],
                'answer': 'A',
                'discipline': 'Radiology',
                'subfield': 'clinical_medcine',
                'field': 'healthcare',
                'answer_index': 0,
                'language': 'ar',
                'image_caption': ['rad'],
                'cross_lingual': False,
            },
        ],
    )
    return files


def test_registration_and_metadata(m4u_env):
    m4u_mod, _, _, _ = m4u_env
    cls = m4u_mod.M4U
    assert cls.TYPE == 'MCQ'
    assert cls.MODALITY == 'IMAGE'
    assert cls.DEFAULT_JUDGE_MODEL == 'exact_matching'
    assert cls.force_use_dataset_prompt is True
    assert cls.PASS_K_HIT_COL == 'hit'
    assert cls.supported_datasets() == [
        'M4U',
        'M4U_EN',
        'M4U_ZH',
        'M4U_DE',
        'M4U_Science',
        'M4U_Engineering',
        'M4U_Healthcare',
        'M4U_MINI',
        'M4U_MINI_EN',
        'M4U_MINI_ZH',
        'M4U_MINI_DE',
        'M4U_MINI_JA',
        'M4U_MINI_AR',
        'M4U_MINI_TH',
    ]
    init_path = Path(__file__).resolve().parents[1] / 'vlmeval' / 'dataset' / '__init__.py'
    init_text = init_path.read_text(encoding='utf-8')
    assert 'from .m4u import M4U' in init_text
    assert 'M4U,' in init_text


@pytest.mark.parametrize(
    'prediction, expected',
    [
        # Direct & punctuation-wrapped letters (5-option A..E question)
        ('B', 'B'),
        ('b', 'B'),
        ('(C)', 'C'),
        ('（D）', 'D'),
        ('[A]', 'A'),
        ('E.', 'E'),
        ('B!', 'B'),
        ('C。', 'C'),
        ('Ｂ', 'B'),
        # Markdown wrappers
        ('**B**', 'B'),
        ('*C*', 'C'),
        ('__D__', 'D'),
        ('`E`', 'E'),
        ('### B', 'B'),
        ('- **C**', 'C'),
        ('> **A**', 'A'),
        ('**Answer: B**', 'B'),
        ('**Answer**: B', 'B'),
        ('**Final Answer:**\n**B**', 'B'),
        ('```text\nC\n```', 'C'),
        ('Not A. {"answer": "B"}', 'B'),
        # English explicit reasoning & concluding choices
        ('The correct answer is **E**.', 'E'),
        ('The answer is **A** (0.05).', 'A'),
        ('The answer is (a).', 'A'),
        ('The answer is a.', 'A'),
        ('Option A is incorrect; option C is correct.', 'C'),
        ('First I ruled out A and C. So **B** is the correct answer.', 'B'),
        ('First I ruled out A and C. Therefore, **B**.', 'B'),
        ('Reasoning -> option D', 'D'),
        ('Answer:\nB\nExplanation: RR = 0.5.', 'B'),
        ('B. 0.5', 'B'),
        ('B. Because the ratio is 0.5.', 'B'),
        # Thinking blocks and LaTeX \boxed{}
        ('<think>Maybe A or C. Actually RR=20 so E.</think>\n**E**', 'E'),
        ('<think>First thought A.</think>\n<think>No, B.</think>\nC', 'C'),
        ('<think>The answer is A.</think>   ', ''),
        ('<think>Let me analyze option A and B...', ''),
        (r'Reasoning: maybe A. Therefore \boxed{\text{C}}.', 'C'),
        (r'\boxed{\textbf{(B)}}', 'B'),
        (r'\boxed{\text{The answer is D}}', 'D'),
        (r'Using $\boxed{F=ma}$, the result is 20.0, so the answer is E.', 'E'),
        (r'\boxed{20.0}', 'E'),
        (r'\boxed{A \text{ or } B}', ''),
        # Multilingual explicit answers with an earlier distractor letter A
        ('排除A，答案：C', 'C'),
        ('不是A，正确答案是（B）。', 'B'),
        ('A和C不对，综上所述，选 **D**。', 'D'),
        ('不是A，答案：Ｂ', 'B'),
        ('Option A ist falsch. Die richtige Antwort ist **B**.', 'B'),
        ('Nicht A. Antwort: (C)', 'C'),
        ('Aではなく、正解はBです。', 'B'),
        ('Aは誤り。答え：**C**', 'C'),
        ('Aではなく、選択肢Dが正しいです。', 'D'),
        ('ليس A، الإجابة الصحيحة هي B.', 'B'),
        ('ليس A، الإجابة الصحيحة هي: C', 'C'),
        ('ليس A. الجواب: D', 'D'),
        ('ไม่ใช่ A คำตอบที่ถูกต้องคือ B', 'B'),
        ('ไม่ใช่ A คำตอบที่ถูกต้องคือ: C', 'C'),
        ('ไม่ใช่ A คำตอบ: D', 'D'),
        # Option text fallback & numeric boundary protection
        ('20.0', 'E'),
        ('0.5', 'B'),
        ('The relative risk is 0.5.', 'B'),
        # False-positive traps, negations, refusals, ambiguity, out-of-range, nulls
        ('A tumor is visible in the left lung.', ''),
        ('The answer is a benign lesion.', ''),
        ('The answer is a 5 cm mass.', ''),
        ('**A**lthough the scan is blurry, **no** lesion is seen.', ''),
        ('The patient has vitamin D deficiency and 37 C fever.', ''),
        ('The answer is A or B.', ''),
        ('Both A and B look plausible.', ''),
        ('The answer is not A.', ''),
        ('Option A is wrong.', ''),
        ('A is incorrect.', ''),
        ('A不对', ''),
        ('不要选A', ''),
        ('Option A ist falsch.', ''),
        ('Aではなく', ''),
        ('First I ruled out A and C. Therefore, B is wrong.', ''),
        ('I cannot determine the answer from this image.', ''),
        ('Cannot determine whether A is true.', ''),
        ('无法判断正确答案。', ''),
        ('F', ''),  # out of range for 5-option A..E
        ('', ''),
        ('   ', ''),
        (None, ''),
        (float('nan'), ''),
        ('Failed to obtain answer via API.', ''),
    ],
)
def test_extract_choice_probes(m4u_env, prediction, expected):
    m4u_mod, _, _, _ = m4u_env
    opts = ['0.05', '0.5', '2.0', '10.0', '20.0']
    assert m4u_mod.extract_choice(prediction, opts) == expected


def test_extract_choice_bounds_and_special_options(m4u_env):
    m4u_mod, _, _, _ = m4u_env
    # 6-option question accepts F
    opts6 = ['Alcohol', 'Ketone', 'Aldehyde', 'Amine', 'Ester', 'Ether']
    assert m4u_mod.extract_choice('The answer is **F**.', opts6) == 'F'
    assert m4u_mod.extract_choice(r'\boxed{\mathrm{F}}', opts6) == 'F'
    assert m4u_mod.extract_choice('Ether', opts6) == 'F'
    # 2-option question rejects C
    assert m4u_mod.extract_choice('C', ['Yes', 'No']) == ''
    assert m4u_mod.extract_choice('B', ['Yes', 'No']) == 'B'
    # Pure-image options never match "<image_1>" as text
    img_opts = ['<image_1>', '<image_2>', '<image_3>', '<image_4>']
    assert m4u_mod.extract_choice('<image_1>', img_opts) == ''
    assert m4u_mod.extract_choice('**A**', img_opts) == 'A'
    # Numeric option "15" does not collide with substring "5"
    assert m4u_mod.extract_choice('15', ['5', '15', '25', '50']) == 'B'
    assert m4u_mod.extract_choice('The value is 15.', ['5', '15', '25', '50']) == 'B'


def test_score_sample(m4u_env):
    m4u_mod, _, _, _ = m4u_env
    opts = ['0.05', '0.5', '2.0', '10.0', '20.0']
    assert m4u_mod.score_sample('**E**', 'E', opts) == (1.0, 'E', 'E')
    assert m4u_mod.score_sample('**B**', 'E', opts) == (0.0, 'B', 'E')
    assert m4u_mod.score_sample('I cannot tell.', 'E', opts) == (0.0, '', 'E')


def test_load_interleaved_prompt_dedup_stub_and_evaluate(m4u_env, monkeypatch):
    m4u_mod, smp, RepeatedDataset, tmp_path = m4u_env
    files = _make_sample_release(tmp_path)

    def fake_download(self, repo_id, revision, filename):
        return files[(repo_id, filename)]

    monkeypatch.setattr(m4u_mod.M4U, '_download', fake_download)

    # 1. Healthcare across en/zh/de tests single-image, multi-image, image-in-options, and dedup
    ds_hc = m4u_mod.M4U('M4U_Healthcare')
    assert len(ds_hc) == 4
    # Row 0 (en) and row 2 (zh) share the exact same image bytes -> same cached file path
    assert ds_hc.dump_image(ds_hc.data.iloc[0]) == ds_hc.dump_image(ds_hc.data.iloc[2])
    # Row 3 (de) has 4 images in options, with the 4th image PNG preserving .png extension
    hc_de_paths = ds_hc.dump_image(ds_hc.data.iloc[3])
    assert len(hc_de_paths) == 4
    assert hc_de_paths[0].endswith('.jpg')
    assert hc_de_paths[3].endswith('.png')
    assert all(Path(p).is_file() for p in hc_de_paths)

    # Interleaved prompt for multi-image question (row 1)
    msg_multi = ds_hc.build_prompt(1)
    img_msgs = [m for m in msg_multi if m['type'] == 'image']
    assert len(img_msgs) == 2
    assert msg_multi[0]['type'] == 'text' and msg_multi[0]['value'].startswith('Compare ')
    assert msg_multi[1]['type'] == 'image'
    assert msg_multi[2]['type'] == 'text' and msg_multi[2]['value'].strip() == 'and'
    assert msg_multi[3]['type'] == 'image'
    assert msg_multi[-1]['value'].endswith(m4u_mod.PROMPT_INSTRUCTIONS['en'])

    # Interleaved prompt for image-in-options (row 3, German)
    msg_opt_imgs = ds_hc.build_prompt(3)
    assert len([m for m in msg_opt_imgs if m['type'] == 'image']) == 4
    assert msg_opt_imgs[-1]['value'].endswith(m4u_mod.PROMPT_INSTRUCTIONS['de'])

    # 2. M4U_MINI_AR tests missing <image_1> fallback (row 0) + Arabic instruction
    ds_ar = m4u_mod.M4U('M4U_MINI_AR')
    assert len(ds_ar) == 3
    msg_missing_tag = ds_ar.build_prompt(0)
    assert msg_missing_tag[0]['type'] == 'image' and Path(msg_missing_tag[0]['value']).is_file()
    assert msg_missing_tag[1]['type'] == 'text'
    assert msg_missing_tag[1]['value'].endswith(m4u_mod.PROMPT_INSTRUCTIONS['ar'])

    # 3. M4U_EN across science/engineering/healthcare (4 items, 2- to 6-option questions)
    ds_en = m4u_mod.M4U('M4U_EN')
    assert len(ds_en) == 4

    stub_replies = {
        0: '<think>Ether is the oxygen bridge.</think>\n**F**',  # science, gold F -> hit
        1: 'The circuit is unstable, so the answer is **B**.',  # engineering, gold B -> hit
        2: r'Relative risk = 20.0 -> \boxed{\text{E}}',  # healthcare, gold E -> hit
        3: 'I cannot determine which option is correct.',  # healthcare, gold D -> miss
    }

    class StubModel:

        def generate(self, msgs):
            img_entries = [m['value'] for m in msgs if m['type'] == 'image']
            assert img_entries and all(Path(p).is_file() for p in img_entries)
            text = ' '.join(' '.join(m['value'] for m in msgs if m['type'] == 'text').split())
            for idx, q in zip(ds_en.data['index'], ds_en.data['question']):
                probe = ' '.join(m4u_mod._IMAGE_TAG_RE.sub(' ', q).split())[:18]
                if probe in text:
                    return stub_replies[idx]
            raise AssertionError(f'Unexpected prompt: {text}')

    model = StubModel()
    preds = [model.generate(ds_en.build_prompt(i)) for i in range(len(ds_en))]
    pred_df = ds_en.data.copy()
    pred_df['prediction'] = preds

    for ext in ('xlsx', 'tsv'):
        eval_file = tmp_path / f'StubModel_M4U_EN.{ext}'
        smp.dump(pred_df, str(eval_file))
        summary = ds_en.evaluate(str(eval_file)).set_index('Category')

        assert summary.loc['Overall', 'N'] == 4
        assert summary.loc['Overall', 'Accuracy'] == pytest.approx(75.0)
        assert summary.loc['Field: science', 'Accuracy'] == pytest.approx(100.0)
        assert summary.loc['Field: engineering', 'Accuracy'] == pytest.approx(100.0)
        assert summary.loc['Field: healthcare', 'Accuracy'] == pytest.approx(50.0)
        assert summary.loc['Language: en', 'Accuracy'] == pytest.approx(75.0)
        assert summary.loc['Cross-lingual', 'Accuracy'] == pytest.approx(100.0)
        assert summary.loc['Monolingual', 'Accuracy'] == pytest.approx(200.0 / 3.0)
        assert summary.loc['Subfield: chemistry', 'Accuracy'] == pytest.approx(100.0)
        assert summary.loc['Subfield: public_health', 'Accuracy'] == pytest.approx(50.0)

        primary = m4u_mod.M4U.report_primary_metric(summary.reset_index())
        assert primary == {'Category=Overall|Accuracy': pytest.approx(75.0)}

    # Minimal prediction file (float index + prediction only) + EVAL_FORMAT=json
    monkeypatch.setenv('EVAL_FORMAT', 'json')
    min_df = pd.DataFrame({'index': [float(i) for i in ds_en.data['index']], 'prediction': preds})
    min_file = tmp_path / 'StubModel_M4U_EN_min.xlsx'
    smp.dump(min_df, str(min_file))
    min_summary = ds_en.evaluate(str(min_file)).set_index('Category')
    assert min_summary.loc['Overall', 'Accuracy'] == pytest.approx(75.0)
    assert (tmp_path / 'StubModel_M4U_EN_min_acc.json').is_file()
    monkeypatch.delenv('EVAL_FORMAT', raising=False)

    # RepeatedDataset (--n-runs 2)
    repeated = RepeatedDataset(ds_en, n_runs=2)
    rep_df = repeated.data.copy()
    # Run 0: 3/4 correct (75%); Run 1: 4/4 correct (100%)
    rep_df['prediction'] = ['F', 'F', 'B', 'B', 'E', 'E', 'A', 'D']
    rep_file = tmp_path / 'StubModel_M4U_EN_rep.xlsx'
    smp.dump(rep_df, str(rep_file))
    rep_res = repeated.evaluate(str(rep_file)).set_index('Category')
    assert rep_res.loc['Overall', 'Accuracy'] == pytest.approx((75.0 + 100.0) / 2.0)
    detail_csv = tmp_path / 'StubModel_M4U_EN_rep_results.csv'
    detail_df = pd.read_csv(detail_csv)
    assert len(detail_df) == 8
    assert set(detail_df['sample_id']) == {0, 1}
    assert detail_df.groupby('orig_index')['hit'].max().mean() == pytest.approx(1.0)
    assert detail_df.groupby('orig_index')['hit'].min().mean() == pytest.approx(0.75)


def test_evaluate_missing_column_raises(m4u_env, tmp_path):
    m4u_mod, smp, _, _ = m4u_env
    ds = m4u_mod.M4U.__new__(m4u_mod.M4U)
    bad_file = tmp_path / 'bad.xlsx'
    smp.dump(pd.DataFrame({'index': [0], 'answer': ['A']}), str(bad_file))
    with pytest.raises(KeyError, match='prediction'):
        ds.evaluate(str(bad_file))
