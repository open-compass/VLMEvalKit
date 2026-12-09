"""Round-trip tests for xlsx cells longer than Excel's 32,767-character limit (vlmeval/smp/file.py).

file.py is imported on its own (with its sibling smp modules) so that the heavy top-level
`vlmeval` package is not needed.
"""
import importlib
import os.path as osp
import sys
import types

import openpyxl
import pandas as pd
import pytest

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))


@pytest.fixture(scope='module')
def F():
    saved = {name: sys.modules.get(name) for name in ('vlmeval', 'vlmeval.smp', 'vlmeval.smp.file')}
    for name, path in (('vlmeval', 'vlmeval'), ('vlmeval.smp', osp.join('vlmeval', 'smp'))):
        module = types.ModuleType(name)
        module.__path__ = [osp.join(ROOT, path)]
        sys.modules[name] = module
    sys.modules.pop('vlmeval.smp.file', None)
    try:
        yield importlib.import_module('vlmeval.smp.file')
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


LIMIT = 32767


def roundtrip(F, tmp_path, data):
    f = str(tmp_path / 'data.xlsx')
    F.dump(data, f)
    return F.load(f), f


def test_long_object_column_roundtrip(F, tmp_path):
    long3 = 'x' * LIMIT + 'y' * LIMIT + 'tail'
    long2 = 'a' * (LIMIT + 1)
    data = pd.DataFrame(
        {'index': [0, 1, 2, 3], 'prediction': pd.Series([long3, 'short', None, long2], dtype=object)}
    )
    back, _ = roundtrip(F, tmp_path, data)
    assert list(back.columns) == ['index', 'prediction']
    assert back['prediction'][0] == long3
    assert back['prediction'][1] == 'short'
    assert pd.isna(back['prediction'][2])
    assert back['prediction'][3] == long2
    assert back['index'].tolist() == [0, 1, 2, 3]


def test_user_column_named_like_overflow_is_kept(F, tmp_path):
    data = pd.DataFrame({'prediction': ['short'], 'prediction__xlsx_overflow_1': ['user data']})
    back, _ = roundtrip(F, tmp_path, data)
    assert list(back.columns) == ['prediction', 'prediction__xlsx_overflow_1']
    assert back.iloc[0].tolist() == ['short', 'user data']


def test_user_column_named_like_overflow_is_kept_next_to_long_cells(F, tmp_path):
    long = 'p' * LIMIT + 'END'
    data = pd.DataFrame({
        'prediction': [long],
        'prediction__xlsx_overflow_1': ['user data'],
        'prediction__xlsx_overflow_1_': ['more user data'],
    })
    original = data.copy()
    back, f = roundtrip(F, tmp_path, data)
    pd.testing.assert_frame_equal(data, original)  # dump does not modify its input
    assert list(back.columns) == list(data.columns)
    assert back['prediction'][0] == long
    assert back['prediction__xlsx_overflow_1'][0] == 'user data'
    assert back['prediction__xlsx_overflow_1_'][0] == 'more user data'
    header = list(pd.read_excel(f).columns)
    assert len(header) == len(set(header)) == 4  # the overflow column got a fresh name


@pytest.mark.parametrize('dtype', ['string', 'string[pyarrow]', 'category', 'str'])
def test_string_like_dtypes_are_split(F, tmp_path, dtype):
    if dtype == 'string[pyarrow]':
        pytest.importorskip('pyarrow')
    if dtype == 'str' and int(pd.__version__.split('.')[0]) < 3:
        pytest.skip('the "str" dtype alias needs pandas >= 3')
    long = 'q' * LIMIT + 'tail'
    data = pd.DataFrame({'index': [0, 1, 2], 'prediction': pd.Series([long, 'short', None], dtype=dtype)})
    back, _ = roundtrip(F, tmp_path, data)
    assert list(back.columns) == ['index', 'prediction']
    assert back['prediction'][0] == long
    assert back['prediction'][1] == 'short'
    assert pd.isna(back['prediction'][2])
    assert data['prediction'].dtype == dtype


def test_numeric_looking_chunks_are_not_parsed(F, tmp_path):
    long = 'z' * LIMIT + '0123'
    back, _ = roundtrip(F, tmp_path, pd.DataFrame({'prediction': [long, 'z' * LIMIT + '1.50']}))
    assert back['prediction'].tolist() == [long, 'z' * LIMIT + '1.50']


def test_overflow_sheet_is_hidden(F, tmp_path):
    _, f = roundtrip(F, tmp_path, pd.DataFrame({'prediction': ['w' * (LIMIT + 5)]}))
    wb = openpyxl.load_workbook(f)
    assert wb.sheetnames[0] != F.XLSX_OVERFLOW_SHEET
    assert wb[F.XLSX_OVERFLOW_SHEET].sheet_state == 'hidden'


def test_short_cells_write_and_load_as_before(F, tmp_path):
    data = pd.DataFrame({
        'index': [1, 2],
        'question': ['q1', 'q2'],
        'answer': ['A', None],
        'score': [0.5, 1.0],
        'prediction__xlsx_overflow_1': ['looks like overflow', 'but is not'],
    })
    back, f = roundtrip(F, tmp_path, data)
    assert openpyxl.load_workbook(f).sheetnames == ['Sheet1']
    pd.testing.assert_frame_equal(back, pd.read_excel(f, keep_default_na=False, na_values=['']))
    assert list(back.columns) == list(data.columns)


def test_xlsx_without_overflow_sheet_loads_unchanged(F, tmp_path):
    f = str(tmp_path / 'plain.xlsx')
    data = pd.DataFrame({'prediction': ['a'], 'prediction__xlsx_overflow_1': ['b']})
    data.to_excel(f, index=False)
    pd.testing.assert_frame_equal(F.load(f), pd.read_excel(f, keep_default_na=False, na_values=['']))


def test_mismatched_overflow_sheet_keeps_all_columns(F, tmp_path):
    _, f = roundtrip(F, tmp_path, pd.DataFrame({'a': ['v' * (LIMIT + 3)], 'b': [1]}))
    wb = openpyxl.load_workbook(f)
    wb[F.XLSX_OVERFLOW_SHEET]['B2'] = 'renamed'
    wb.save(f)
    back = F.load(f)
    assert list(back.columns) == ['a', 'b', 'a__xlsx_overflow_1']


def test_reordered_base_columns_keep_all_columns(F, tmp_path, monkeypatch):
    # The overflow column stays in place, but its base column has moved: the tail must not be
    # appended to whichever column now sits at the stored position.
    _, f = roundtrip(F, tmp_path, pd.DataFrame({'a': ['v' * (LIMIT + 3)], 'b': ['short']}))
    wb = openpyxl.load_workbook(f)
    ws = wb[wb.sheetnames[0]]
    for row in ws.iter_rows(min_col=1, max_col=2):
        row[0].value, row[1].value = row[1].value, row[0].value
    wb.save(f)
    warnings = []
    monkeypatch.setattr(F.logger, 'warning', lambda msg, *args, **kwargs: warnings.append(msg))
    back = F.load(f)
    assert list(back.columns) == ['b', 'a', 'a__xlsx_overflow_1']
    assert back['b'][0] == 'short'
    assert back['a'][0] == 'v' * LIMIT
    assert back['a__xlsx_overflow_1'][0] == 'vvv'
    assert len(warnings) == 1 and F.XLSX_OVERFLOW_SHEET in warnings[0]
