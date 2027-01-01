"""Tests for the TAT-DQA visually-rich document QA benchmark."""

import importlib.util
import json
import math
import sys
import types
import zipfile
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image


@pytest.fixture()
def tat_dqa_env(monkeypatch, tmp_path):
    """Load real vlmeval.smp, ImageBaseDataset, RepeatedDataset, and TATDQA."""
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

    spec = importlib.util.spec_from_file_location('vlmeval.dataset.tat_dqa',
                                                  repo / 'vlmeval' / 'dataset' / 'tat_dqa.py')
    tat_mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset.tat_dqa', tat_mod)
    spec.loader.exec_module(tat_mod)
    return tat_mod, smp, RepeatedDataset, tmp_path


def _make_png_bytes(color, size=(120, 160)):
    buf = BytesIO()
    Image.new('RGB', size, color=color).save(buf, format='PNG')
    return buf.getvalue()


def _make_sample_release(tmp_path):
    doc1_id = 'a' * 32
    doc2_id = 'b' * 32
    records = [
        {
            'doc': {
                'uid': doc1_id,
                'page': 1,
                'source': 'alpha_2019.pdf'
            },
            'questions': [
                {
                    'uid': 'q-span-million',
                    'question': 'How much was 2019 salaries and fees?',
                    'answer': ['4'],
                    'answer_type': 'span',
                    'scale': 'million',
                },
                {
                    'uid': 'q-arith-pct',
                    'question': 'What was the percentage change in total assets?',
                    'answer': -48.18,
                    'answer_type': 'arithmetic',
                    'scale': 'percent',
                },
                {
                    'uid': 'q-count',
                    'question': 'How many periods are highlighted in the table?',
                    'answer': '6',
                    'answer_type': 'count',
                    'scale': '',
                },
            ],
        },
        {
            # Mirrors the real release where doc['page'] == 1 while doc JSON and PDF have 2 pages.
            'doc': {
                'uid': doc2_id,
                'page': 1,
                'source': 'beta_2019.pdf'
            },
            'questions': [
                {
                    'uid': 'q-multi-span',
                    'question': 'What are the respective proportions of cost of revenue in 2017 and 2018?',
                    'answer': ['55%', '50%'],
                    'answer_type': 'multi-span',
                    'scale': '',
                },
                {
                    'uid': 'q-span-text',
                    'question': 'How is fair value determined?',
                    'answer': ['using valuation techniques'],
                    'answer_type': 'span',
                    'scale': '',
                },
                {
                    'uid': 'q-arith-thousand',
                    'question': 'What was the net change in APAC assets?',
                    'answer': -134,
                    'answer_type': 'arithmetic',
                    'scale': 'thousand',
                },
            ],
        },
    ]

    test_json = tmp_path / 'tatdqa_dataset_test_gold.json'
    test_json.write_text(json.dumps(records, ensure_ascii=False), encoding='utf-8')

    zip_path = tmp_path / 'tatdqa_docs_test.zip'
    with zipfile.ZipFile(zip_path, 'w') as zf:
        zf.writestr(f'test/{doc1_id}.json', json.dumps({'pages': [{'page': 1}]}))
        zf.writestr(f'test/{doc1_id}.pdf', b'%PDF-FAKE-1PAGE')
        zf.writestr(f'test/{doc1_id}_1.png', _make_png_bytes('gray', size=(224, 224)))

        zf.writestr(f'test/{doc2_id}.json', json.dumps({'pages': [{'page': 1}, {'page': 2}]}))
        zf.writestr(f'test/{doc2_id}.pdf', b'%PDF-FAKE-2PAGES')
        zf.writestr(f'test/{doc2_id}_1.png', _make_png_bytes('gray', size=(224, 224)))
        zf.writestr(f'test/{doc2_id}_2.png', _make_png_bytes('gray', size=(224, 224)))

    rendered_pages = {
        b'%PDF-FAKE-1PAGE': [_make_png_bytes('red', size=(1224, 1584))],
        b'%PDF-FAKE-2PAGES': [
            _make_png_bytes('green', size=(1224, 1584)),
            _make_png_bytes('blue', size=(1224, 1584)),
        ],
    }
    return {
        'tatdqa_dataset_test_gold.json': str(test_json),
        'tatdqa_docs_test.zip': str(zip_path),
    }, rendered_pages


def test_registration_and_metadata(tat_dqa_env):
    tat_mod, _, _, _ = tat_dqa_env
    cls = tat_mod.TATDQA
    assert cls.TYPE == 'VQA'
    assert cls.MODALITY == 'IMAGE'
    assert cls.force_use_dataset_prompt is True
    assert cls.PASS_K_HIT_COL == 'em'
    assert cls.HF_REPO == 'next-tat/TAT-DQA'
    assert cls.HF_REVISION == 'bc46208b22f0bfe47152c98fd0938d238ce868c2'
    assert cls.supported_datasets() == ['TAT_DQA', 'TAT_DQA_TEST', 'TAT_DQA_DEV']

    init_path = Path(__file__).resolve().parents[1] / 'vlmeval' / 'dataset' / '__init__.py'
    init_text = init_path.read_text(encoding='utf-8')
    assert 'from .tat_dqa import TATDQA' in init_text
    assert 'TATDQA,' in init_text


@pytest.mark.parametrize(
    'gold, pred, pred_scale, exp_em, exp_f1, exp_scale_em',
    [
        # Exact parity with Doc2SoarGraph TATEmAndF1 (commit 71a02715849942b79c1f74934a139e4b56fc6826)
        ({
            'answer': ['4'],
            'answer_type': 'span',
            'scale': 'million'
        }, '4', 'million', 1.0, 1.0, 1.0),
        ({
            'answer': ['4'],
            'answer_type': 'span',
            'scale': 'million'
        }, '4000000', '', 1.0, 1.0, 0.0),
        ({
            'answer': ['4'],
            'answer_type': 'span',
            'scale': 'million'
        }, '4 million', '', 1.0, 1.0, 0.0),
        ({
            'answer': ['4'],
            'answer_type': 'span',
            'scale': 'million'
        }, '4 million', 'million', 0.0, 0.0, 1.0),
        ({
            'answer': -48.18,
            'answer_type': 'arithmetic',
            'scale': 'percent'
        }, -48.18, 'percent', 1.0, 1.0, 1.0),
        ({
            'answer': -48.18,
            'answer_type': 'arithmetic',
            'scale': 'percent'
        }, '-48.18%', 'percent', 1.0, 1.0, 1.0),
        ({
            'answer': -48.18,
            'answer_type': 'arithmetic',
            'scale': 'percent'
        }, '-48.18%', '', 1.0, 1.0, 0.0),
        ({
            'answer': -48.18,
            'answer_type': 'arithmetic',
            'scale': 'percent'
        }, '(48.18%)', '', 1.0, 1.0, 0.0),
        ({
            'answer': -48.18,
            'answer_type': 'arithmetic',
            'scale': 'percent'
        }, -0.4818, '', 0.0, 0.0, 0.0),
        ({
            'answer': 0,
            'answer_type': 'arithmetic',
            'scale': ''
        }, '0', '', 1.0, 1.0, 1.0),
        ({
            'answer': 0,
            'answer_type': 'arithmetic',
            'scale': ''
        }, '0.00', '', 1.0, 1.0, 1.0),
        ({
            'answer': -134,
            'answer_type': 'arithmetic',
            'scale': 'thousand'
        }, '(134)', 'thousand', 1.0, 1.0, 1.0),
        ({
            'answer': '6',
            'answer_type': 'count',
            'scale': ''
        }, '6', '', 1.0, 1.0, 1.0),
        ({
            'answer': '6',
            'answer_type': 'count',
            'scale': ''
        }, '5', '', 0.0, 0.0, 1.0),
        ({
            'answer': ['55%', '50%'],
            'answer_type': 'multi-span',
            'scale': ''
        }, ['50%', '55%'], '', 1.0, 1.0, 1.0),
        ({
            'answer': ['55%', '50%'],
            'answer_type': 'multi-span',
            'scale': ''
        }, ['50%'], '', 0.0, 0.67, 1.0),
        (
            {
                'answer': ['Sales-based Milestones', 'License Revenues'],
                'answer_type': 'multi-span',
                'scale': ''
            },
            ['Sales-based Milestones'],
            '',
            0.0,
            0.67,
            1.0,
        ),
        ({
            'answer': ['$963,947'],
            'answer_type': 'span',
            'scale': ''
        }, '963947', '', 1.0, 1.0, 1.0),
        ({
            'answer': ['$963,947'],
            'answer_type': 'span',
            'scale': ''
        }, '', '', 0.0, 0.0, 1.0),
        ({
            'answer': ['$963,947'],
            'answer_type': 'span',
            'scale': ''
        }, [], '', 0.0, 0.0, 1.0),
        ({
            'answer': ['$963,947'],
            'answer_type': 'span',
            'scale': ''
        }, None, None, 0.0, 0.0, 0.0),
        ({
            'answer': 12.5,
            'answer_type': 'arithmetic',
            'scale': 'percent'
        }, float('nan'), 'percent', 0.0, 0.0, 1.0),
        ({
            'answer': 12.5,
            'answer_type': 'arithmetic',
            'scale': 'percent'
        }, float('inf'), 'percent', 0.0, 0.0, 1.0),
        ({
            'answer': 12.345,
            'answer_type': 'arithmetic',
            'scale': ''
        }, 12.35, '', 1.0, 1.0, 1.0),
        ({
            'answer': 2.675,
            'answer_type': 'arithmetic',
            'scale': ''
        }, 2.67, '', 1.0, 1.0, 1.0),
        ({
            'answer': 2.675,
            'answer_type': 'arithmetic',
            'scale': ''
        }, 2.68, '', 0.0, 0.0, 1.0),
        ({
            'answer': ['the quick brown fox'],
            'answer_type': 'span',
            'scale': ''
        }, 'quick brown dog', '', 0.0, 0.67, 1.0),
        ({
            'answer': ['$15.5 million'],
            'answer_type': 'span',
            'scale': 'million'
        }, ['$15.5 million'], 'million', 1.0, 1.0, 1.0),
        ({
            'answer': ['`70.07'],
            'answer_type': 'span',
            'scale': ''
        }, ['`70.07'], '', 1.0, 1.0, 1.0),
    ],
)
def test_score_answer_doc2soargraph_parity(tat_dqa_env, gold, pred, pred_scale, exp_em, exp_f1, exp_scale_em):
    tat_mod, _, _, _ = tat_dqa_env
    em, f1, scale_em, _, _ = tat_mod.score_answer(gold, pred, pred_scale)
    assert em == exp_em
    assert f1 == exp_f1
    assert scale_em == exp_scale_em


@pytest.mark.parametrize(
    'reply, exp_ans, exp_scale, exp_valid',
    [
        # Strict JSON replies
        ('{"answer": 21234, "scale": "thousand"}', 21234, 'thousand', True),
        ('{"answer": -48.18, "scale": "percent"}', -48.18, 'percent', True),
        ('{"answer": ["55%", "50%"], "scale": ""}', ['55%', '50%'], '', True),
        ('{"answer": "6"}', '6', '', True),
        ('{"answer": "6", "scale": null}', '6', '', True),
        ('{"answer": "6", "scale": "None"}', '6', '', True),
        ('{"answer": 4, "scale": "Millions"}', 4, 'million', True),
        ('{"answer": 12.5, "scale": "%"}', 12.5, 'percent', True),
        ('{"answer": [2019, 2018], "scale": ""}', ['2019', '2018'], '', True),
        # Thinking blocks and markdown fences around JSON
        (
            '<think>Step 1: maybe {"answer": 999, "scale": "billion"}</think>\n{"answer": 50, "scale": "million"}',
            50,
            'million',
            True,
        ),
        (
            '<THINK>reasoning</THINK>\n```json\n{"answer": -48.18, "scale": "percent"}\n```',
            -48.18,
            'percent',
            True,
        ),
        (
            'Based on the table:\n```json\n{"answer": 82884, "scale": "million"}\n```\nHope that helps!',
            82884,
            'million',
            True,
        ),
        (
            'Draft:\n```\n{"answer": 1, "scale": ""}\n```\nFinal:\n```json\n{"answer": 6, "scale": ""}\n```',
            6,
            '',
            True,
        ),
        ('**{"answer": 82884, "scale": "million"}**', 82884, 'million', True),
        ('`{"answer": "6", "scale": ""}`', '6', '', True),
        (r'\boxed{{"answer": 6, "scale": ""}}', 6, '', True),
        (r'\boxed{\{"answer": 6, "scale": ""\}}', 6, '', True),
        (r'Computing $\frac{1}{2}$ yields {"answer": 0.5, "scale": ""}.', 0.5, '', True),
        # Unclosed thinking block and invalid JSON schemas must fail cleanly
        ('<think>Still thinking about {"answer": 4, "scale": "million"}', None, None, False),
        ('{"answer": true, "scale": ""}', None, None, False),
        ('{"answer": null, "scale": ""}', None, None, False),
        ('{"answer": {"nested": 1}, "scale": ""}', None, None, False),
        ('{"answer": 1, "scale": "euros"}', None, None, False),
        ('{"answer": [], "scale": ""}', None, None, False),
        ('{"answer": "", "scale": ""}', None, None, False),
        ('{"answer": 5, "scale": "", "extra": 1}', None, None, False),
        # Real chat-model plain-text and markdown replies (non-JSON fallback)
        ('**$82,884 million**', '$82,884', 'million', False),
        ('*21,234 thousand*', '21,234', 'thousand', False),
        ('**-48.18%**', '-48.18', 'percent', False),
        ('**−48.18%**', '-48.18', 'percent', False),
        ('**(48.18%)**', '(48.18)', 'percent', False),
        ('**(134) thousand**', '(134)', 'thousand', False),
        ('**3.5 billion**', '3.5', 'billion', False),
        ('`$963,947`', '$963,947', '', False),
        ('**Answer:** 6', '6', '', False),
        ('*Answer: 6*', '6', '', False),
        ('**Final Answer:** **$82,884 million**', '$82,884', 'million', False),
        ('### Answer\nusing valuation techniques', 'using valuation techniques', '', False),
        ('The answer is **6**.', '6', '', False),
        ('The answer is **$82,884 million**.', '$82,884', 'million', False),
        ('<think>100 - 40 = 60</think>\n\n**60 million**', '60', 'million', False),
        (r'\boxed{21,234}', '21,234', '', False),
        (r'\boxed{\text{21,234 thousand}}', '21,234', 'thousand', False),
        (r'\boxed{48.18\%}', '48.18', 'percent', False),
        (r'\boxed{−48.18\%}', '-48.18', 'percent', False),
        ('- 55%\n- 50%', ['55%', '50%'], '', False),
        ('**Final Answer:**\n- Sales-based Milestones\n- License Revenues',
         ['Sales-based Milestones', 'License Revenues'], '', False),
        ('1. 2019\n2. 2018\n3. 2017', ['2019', '2018', '2017'], '', False),
        # Empty and missing replies
        ('', None, None, False),
        ('   ', None, None, False),
        (None, None, None, False),
        (float('nan'), None, None, False),
        (float('inf'), None, None, False),
    ],
)
def test_parse_prediction_chat_replies(tat_dqa_env, reply, exp_ans, exp_scale, exp_valid):
    tat_mod, _, _, _ = tat_dqa_env
    ans, scale, valid = tat_mod.parse_prediction(reply)
    assert ans == exp_ans
    assert scale == exp_scale
    assert valid is exp_valid


def test_chat_reply_end_to_end_scoring(tat_dqa_env):
    tat_mod, _, _, _ = tat_dqa_env
    gold_arith = {'answer': -48.18, 'answer_type': 'arithmetic', 'scale': 'percent'}
    for good_reply in (
            '<think>ratio = -0.4818 = -48.18%</think>\n```json\n{"answer": -48.18, "scale": "percent"}\n```',
            '**Final Answer:** **−48.18%**',
            r'Therefore the result is \boxed{-48.18\%}',
            '**(48.18%)**',
    ):
        ans, sc, _ = tat_mod.parse_prediction(good_reply)
        em, f1, scale_em, _, _ = tat_mod.score_answer(gold_arith, ans, sc)
        assert (em, f1, scale_em) == (1.0, 1.0, 1.0)

    for bad_reply in (
            'I cannot tell from the provided image.',
            '<think>Maybe -48.18%...',
            '{"answer": true, "scale": "percent"}',
            'The percentage change was -48.18% in 2019 compared to 2018.',
    ):
        ans, sc, _ = tat_mod.parse_prediction(bad_reply)
        em, f1, _, _, _ = tat_mod.score_answer(gold_arith, ans, sc)
        assert (em, f1) == (0.0, 0.0)


def test_load_multipage_prompt_caching_and_xlsx_eval(tat_dqa_env, monkeypatch):
    tat_mod, smp, RepeatedDataset, tmp_path = tat_dqa_env
    files, rendered_pages = _make_sample_release(tmp_path)
    render_calls = []

    def fake_render(pdf_bytes, dpi=144):
        render_calls.append(dpi)
        return rendered_pages[pdf_bytes]

    monkeypatch.setattr(tat_mod.TATDQA, '_download', lambda self, fn: files[fn])
    monkeypatch.setattr(tat_mod, '_render_pdf_pages', fake_render)

    ds = tat_mod.TATDQA(dataset='TAT_DQA')
    assert len(ds.data) == 6
    assert len(render_calls) == 2 and all(dpi == 144 for dpi in render_calls)

    # Doc 2 has doc['page']==1 in annotation JSON, but 2 pages in document metadata/PDF.
    p_single = ds.build_prompt(0)
    assert len([m for m in p_single if m['type'] == 'image']) == 1
    assert p_single[-1]['type'] == 'text'
    assert 'How much was 2019 salaries and fees?' in p_single[-1]['value']

    p_multi = ds.build_prompt(ds.data.iloc[3])
    img_paths = [m['value'] for m in p_multi if m['type'] == 'image']
    assert len(img_paths) == 2
    assert img_paths[0].endswith('_1.png') and img_paths[1].endswith('_2.png')
    for path in img_paths:
        with Image.open(path) as im:
            assert im.size == (1224, 1584)

    # Re-instantiating reuses cached rendered PNGs without re-rendering PDFs.
    ds_cached = tat_mod.TATDQA(dataset='TAT_DQA')
    assert len(ds_cached.data) == 6
    assert len(render_calls) == 2

    # Round-trip predictions through real .xlsx and .tsv (verifying empty scale NaN & JSON answer handling).
    preds = [
        '{"answer": "4", "scale": "million"}',
        '<think>compute</think>\n```json\n{"answer": -48.18, "scale": "percent"}\n```',
        '**Answer:** 6',
        '{"answer": ["50%"], "scale": ""}',
        '### Answer\nusing valuation techniques',
        'I cannot determine the value.',
    ]
    eval_df = ds.data.copy()
    eval_df['prediction'] = preds
    for ext in ('xlsx', 'tsv'):
        eval_file = str(tmp_path / f'model_TAT_DQA.{ext}')
        smp.dump(eval_df, eval_file)

        summary = ds.evaluate(eval_file)
        by_cat = summary.set_index('Category')
        assert int(by_cat.loc['Overall', 'N']) == 6
        assert math.isclose(by_cat.loc['Overall', 'EM'], 4 / 6 * 100.0, rel_tol=1e-6)
        assert math.isclose(by_cat.loc['Overall', 'F1'], (4 + 0.67) / 6 * 100.0, rel_tol=1e-6)
        assert math.isclose(by_cat.loc['Overall', 'Scale_Acc'], 5 / 6 * 100.0, rel_tol=1e-6)
        assert math.isclose(by_cat.loc['Overall', 'JSON_Valid'], 3 / 6 * 100.0, rel_tol=1e-6)
        assert int(by_cat.loc['Pages: 1', 'N']) == 3
        assert int(by_cat.loc['Pages: 2+', 'N']) == 3
        assert int(by_cat.loc['Scale: none', 'N']) == 3

        primary = tat_mod.TATDQA.report_primary_metric(summary)
        assert list(primary.keys()) == ['Category=Overall|EM']
        assert math.isclose(primary['Category=Overall|EM'], 4 / 6 * 100.0, rel_tol=1e-6)

    # Metadata alignment when eval file has only float-typed index and prediction, with EVAL_FORMAT=json.
    monkeypatch.setenv('EVAL_FORMAT', 'json')
    minimal_file = str(tmp_path / 'minimal_TAT_DQA.xlsx')
    smp.dump(pd.DataFrame({'index': [float(i) for i in ds.data['index']], 'prediction': preds}), minimal_file)
    summary_min = ds.evaluate(minimal_file)
    assert math.isclose(summary_min.set_index('Category').loc['Overall', 'EM'], 4 / 6 * 100.0, rel_tol=1e-6)
    assert (tmp_path / 'minimal_TAT_DQA_acc.json').is_file()
    monkeypatch.delenv('EVAL_FORMAT', raising=False)

    # RepeatedDataset (--n-runs 2) averages metrics across runs and writes aligned per-sample hits.
    rep = RepeatedDataset(ds, n_runs=2)
    rep_df = rep.data.copy()
    oracle = [json.dumps({'answer': json.loads(a), 'scale': s}) for a, s in zip(ds.data['answer'], ds.data['scale'])]
    rep_preds = []
    for i in range(len(ds.data)):
        rep_preds.append(oracle[i])
        rep_preds.append('wrong answer' if i % 2 == 0 else oracle[i])
    rep_df['prediction'] = rep_preds
    rep_file = str(tmp_path / 'rep_TAT_DQA.xlsx')
    smp.dump(rep_df, rep_file)
    rep_summary = rep.evaluate(rep_file).set_index('Category')
    assert math.isclose(rep_summary.loc['Overall', 'EM'], 75.0, rel_tol=1e-6)
    detail_df = pd.read_csv(tmp_path / 'rep_TAT_DQA_results.csv')
    assert len(detail_df) == 12
    assert set(detail_df['sample_id']) == {0, 1}
    assert math.isclose(detail_df.groupby('orig_index')['em'].max().mean(), 1.0, rel_tol=1e-6)
    assert math.isclose(detail_df.groupby('orig_index')['em'].min().mean(), 0.5, rel_tol=1e-6)


def test_pdf_renderer_fallbacks_and_errors(tat_dqa_env, monkeypatch):
    tat_mod, _, _, tmp_path = tat_dqa_env

    # Clear all PDF backends to verify actionable ImportError.
    for mod in ('pymupdf', 'fitz', 'pypdfium2', 'pdf2image'):
        monkeypatch.setitem(sys.modules, mod, None)
    with pytest.raises(ImportError, match='224x224 thumbnails'):
        tat_mod._render_pdf_pages(b'%PDF-1.4')

    # Verify pymupdf backend path with a lightweight mock module.
    png_stub = _make_png_bytes('purple', size=(300, 400))

    class _FakePix:

        def tobytes(self, fmt):
            assert fmt == 'png'
            return png_stub

    class _FakePage:

        def get_pixmap(self, dpi=144, alpha=False):
            assert dpi == 144 and alpha is False
            return _FakePix()

    class _FakeDoc:

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def __iter__(self):
            return iter([_FakePage()])

    fake_pymupdf = types.ModuleType('pymupdf')
    fake_pymupdf.open = lambda stream, filetype: _FakeDoc()
    monkeypatch.setitem(sys.modules, 'pymupdf', fake_pymupdf)
    pages = tat_mod._render_pdf_pages(b'%PDF-1.4', dpi=144)
    assert pages == [png_stub]

    # Invalid doc_id path traversal is rejected before touching zip/filesystem.
    zip_path = tmp_path / 'empty.zip'
    with zipfile.ZipFile(zip_path, 'w'):
        pass
    ds = object.__new__(tat_mod.TATDQA)
    ds.img_root = str(tmp_path / 'imgs')
    with zipfile.ZipFile(zip_path) as zf:
        with pytest.raises(ValueError, match='Invalid TAT-DQA document ID'):
            ds._prepare_doc_pages(zf, 'test', '../escape')
