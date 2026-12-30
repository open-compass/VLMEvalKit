import csv
import datetime
import functools
import hashlib
import json
import mimetypes
import multiprocessing as mp
import os
import os.path as osp
import pickle
import re
import shutil
import time
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import validators

from .log import get_logger
from .misc import toliststr
from .vlm import decode_base64_to_image_file

NEW_EVAL_ID_PATTERN = re.compile(r'^T\d{8}-\d{6}$')
LEGACY_EVAL_ID_PATTERN = re.compile(r'^T\d{8}_G([0-9a-fA-F]+)$')
RUN_STATUS_NAME = 'status.json'
INFER_FAIL_MSG = 'Failed to obtain answer'
# Excel stores at most 32,767 characters per cell; xlsxwriter silently cuts longer strings.
XLSX_CELL_LIMIT = 32767
# `dump` writes the text beyond the limit to extra columns appended after the data and lists them,
# by position, in a hidden sheet. `load` only joins the columns listed there, so files without that
# sheet, and user columns that merely look like overflow columns, are read unchanged.
XLSX_OVERFLOW_TAG = '__xlsx_overflow_'
XLSX_OVERFLOW_SHEET = '__vlmeval_xlsx_overflow__'
XLSX_OVERFLOW_FIELDS = ['overflow_column', 'overflow_name', 'base_column', 'base_name', 'chunk']
logger = get_logger(__name__)


def _may_hold_text(dtype):
    return (
        pd.api.types.is_object_dtype(dtype)
        or pd.api.types.is_string_dtype(dtype)
        or isinstance(dtype, pd.CategoricalDtype)
    )


def _split_xlsx_overflow(data):
    """Move the part of each string cell beyond Excel's per-cell limit into overflow columns.

    Returns the frame to write and a frame describing the overflow columns (None if there are none).
    Columns are addressed by position, so duplicate or non-string column names are handled too.
    """
    long_cols = []
    for pos in range(data.shape[1]):
        column = data.iloc[:, pos]
        if not _may_hold_text(column.dtype):
            continue
        max_len = max((len(x) for x in column if isinstance(x, str)), default=0)
        if max_len > XLSX_CELL_LIMIT:
            long_cols.append((pos, max_len))
    if not long_cols:
        return data, None

    data = data.copy()
    taken = {str(col) for col in data.columns}
    overflow, meta = {}, []
    for pos, max_len in long_cols:
        base = data.columns[pos]
        dtype = data.iloc[:, pos].dtype
        if isinstance(dtype, pd.CategoricalDtype):
            dtype = object
        values = list(data.iloc[:, pos])
        head = [x[:XLSX_CELL_LIMIT] if isinstance(x, str) else x for x in values]
        data.isetitem(pos, pd.Series(head, index=data.index, dtype=dtype))
        n_chunks = -(-max_len // XLSX_CELL_LIMIT)
        for k in range(1, n_chunks):
            name = f'{base}{XLSX_OVERFLOW_TAG}{k}'
            while name in taken:  # never overwrite or shadow an existing column
                name += '_'
            taken.add(name)
            start, end = k * XLSX_CELL_LIMIT, (k + 1) * XLSX_CELL_LIMIT
            overflow[name] = [x[start:end] if isinstance(x, str) and len(x) > start else None for x in values]
            meta.append([data.shape[1] + len(overflow) - 1, name, pos, str(base), k])
        logger.warning(
            f'Column {base!r} has cells longer than the xlsx limit of {XLSX_CELL_LIMIT} characters, '
            f'the excess is stored in {n_chunks - 1} overflow column(s). '
            'To open the data with other software, use scripts/convert_overflow_xlsx.py to convert this file '
            'to TSV, CSV, or JSON.'
        )
    data = pd.concat([data, pd.DataFrame(overflow, index=data.index, dtype=object)], axis=1)
    return data, pd.DataFrame(meta, columns=XLSX_OVERFLOW_FIELDS)


def _parse_xlsx_overflow_sheet(meta, columns):
    """Validate the hidden overflow sheet against the header of the data sheet.

    Returns a list of (overflow position, base position, chunk) or None if the sheet does not match,
    e.g. because the file was edited by hand after `dump`.
    """
    try:
        rows = [
            (
                int(r['overflow_column']),
                str(r['overflow_name']),
                int(r['base_column']),
                str(r['base_name']),
                int(r['chunk']),
            )
            for _, r in meta.iterrows()
        ]
    except (KeyError, TypeError, ValueError):
        return None
    overflow_pos = {o for o, _, _, _, _ in rows}
    n_cols = len(columns)
    for o, name, b, base_name, _ in rows:
        if not (0 <= o < n_cols and 0 <= b < n_cols) or b in overflow_pos:
            return None
        # Both the overflow column and its base column must still be where `dump` put them,
        # e.g. reordering the base columns by hand must not append the text to another column.
        if str(columns[o]) != name or str(columns[b]) != base_name:
            return None
    return [(o, b, k) for o, _, b, _, k in rows] or None


def _join_xlsx_overflow(data, rows, raw):
    """Inverse of `_split_xlsx_overflow`.

    `rows` comes from `_parse_xlsx_overflow_sheet`; `raw` holds the base and overflow columns, sorted by
    position and read with dtype=object, so that chunks such as '0123' are not parsed as numbers.
    """
    positions = sorted({o for o, _, _ in rows} | {b for _, b, _ in rows})
    column_of = {pos: list(raw.iloc[:, i]) for i, pos in enumerate(positions)}
    groups = {}
    for o, b, k in rows:
        groups.setdefault(b, []).append((k, o))
    for b, parts in groups.items():
        tails = [column_of[o] for _, o in sorted(parts)]
        joined = []
        for i, value in enumerate(column_of[b]):
            tail = ''.join(str(t[i]) for t in tails if not pd.isna(t[i]))
            joined.append(f'{value}{tail}' if tail else value)
        data.isetitem(b, pd.Series(joined, index=data.index))
    overflow_pos = {o for o, _, _ in rows}
    return data.iloc[:, [pos for pos in range(data.shape[1]) if pos not in overflow_pos]]


def _load_xlsx(f):
    with pd.ExcelFile(f) as xls:
        data = pd.read_excel(xls, keep_default_na=False, na_values=[''])
        if XLSX_OVERFLOW_SHEET not in xls.sheet_names:
            return data
        meta = pd.read_excel(xls, sheet_name=XLSX_OVERFLOW_SHEET, keep_default_na=False)
        rows = _parse_xlsx_overflow_sheet(meta, data.columns)
        if rows is None:
            logger.warning(f'{f}: ignoring the {XLSX_OVERFLOW_SHEET!r} sheet, it does not match the data sheet.')
            return data
        positions = sorted({o for o, _, _ in rows} | {b for _, b, _ in rows})
        raw = pd.read_excel(xls, usecols=positions, dtype=object, keep_default_na=False, na_values=[''])
    return _join_xlsx_overflow(data, rows, raw)


def decode_img_omni(tup, convert_rgb=True):
    root, im, p = tup
    images = toliststr(im)
    paths = toliststr(p)
    if len(images) > 1 and len(paths) == 1:
        stem, suffix = osp.splitext(paths[0])
        paths = [f'{stem}_{i}{suffix}' for i in range(len(images))]

    assert len(images) == len(paths)
    paths = [osp.join(root, p) for p in paths]
    for p, im in zip(paths, images):
        if osp.exists(p):
            continue
        if isinstance(im, str) and len(im) > 64:
            decode_base64_to_image_file(im, p, convert_rgb=convert_rgb)
    return paths


def localize_df(data, dname, nproc=32, convert_rgb=True):
    assert 'image' in data
    indices = list(data['index'])
    indices_str = [str(x) for x in indices]
    images = list(data['image'])
    image_map = {x: y for x, y in zip(indices_str, images)}

    root = LMUDataRoot()
    root = osp.join(root, 'images', dname)
    os.makedirs(root, exist_ok=True)

    if 'image_path' in data:
        img_paths = list(data['image_path'])
    else:
        img_paths = []
        ext = 'jpg' if convert_rgb else 'png'
        for i in indices_str:
            if len(image_map[i]) <= 64 and isinstance(image_map[i], str):
                idx = image_map[i]
                assert idx in image_map and len(image_map[idx]) > 64
                img_paths.append(f'{idx}.{ext}')
            else:
                img_paths.append(f'{i}.{ext}')

    tups = [(root, im, p) for p, im in zip(img_paths, images)]

    with mp.Pool(nproc) as pool:
        ret = pool.map(functools.partial(decode_img_omni, convert_rgb=convert_rgb), tups)
    data.pop('image')
    if 'image_path' not in data:
        data['image_path'] = [x[0] if len(x) == 1 else x for x in ret]
    return data


def LMUDataRoot():
    if 'LMUData' in os.environ and osp.exists(os.environ['LMUData']):
        return os.environ['LMUData']
    home = osp.expanduser('~')
    root = osp.join(home, 'LMUData')
    os.makedirs(root, exist_ok=True)
    return root


def HFCacheRoot():
    cache_list = ['HF_HUB_CACHE', 'HUGGINGFACE_HUB_CACHE', 'HF_HOME']
    for cache_name in cache_list:
        if cache_name in os.environ and osp.exists(os.environ[cache_name]):
            if cache_name in ['HF_HUB_CACHE', 'HUGGINGFACE_HUB_CACHE']:
                return os.environ[cache_name]
            else:
                return osp.join(os.environ[cache_name], 'hub')
    home = osp.expanduser('~')
    root = osp.join(home, '.cache', 'huggingface', 'hub')
    os.makedirs(root, exist_ok=True)
    return root


def MMBenchOfficialServer(dataset_name):
    root = LMUDataRoot()

    if dataset_name in ['MMBench', 'MMBench_V11', 'MMBench_CN', 'MMBench_CN_V11']:
        ans_file = f'{root}/{dataset_name}.tsv'
        if osp.exists(ans_file):
            data = load(ans_file)
            if 'answer' in data and sum([pd.isna(x) for x in data['answer']]) == 0:
                return True

    if dataset_name in ['MMBench_TEST_EN', 'MMBench_TEST_CN', 'MMBench_TEST_EN_V11', 'MMBench_TEST_CN_V11']:
        ans_file1 = f'{root}/{dataset_name}.tsv'
        mapp = {
            'MMBench_TEST_EN': 'MMBench', 'MMBench_TEST_CN': 'MMBench_CN',
            'MMBench_TEST_EN_V11': 'MMBench_V11', 'MMBench_TEST_CN_V11': 'MMBench_CN_V11',
        }
        ans_file2 = f'{root}/{mapp[dataset_name]}.tsv'
        for f in [ans_file1, ans_file2]:
            if osp.exists(f):
                data = load(f)
                if 'answer' in data and sum([pd.isna(x) for x in data['answer']]) == 0:
                    return True
    return False


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj,
                      (np.int_, np.intc, np.intp, np.int8, np.int16, np.int32, np.int64,
                       np.uint8, np.uint16, np.uint32, np.uint64)):
            return int(obj)
        elif isinstance(obj, (np.float16, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.complex64, np.complex128)):
            return {'real': obj.real, 'imag': obj.imag}
        elif isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        elif isinstance(obj, (np.bool_)):
            return bool(obj)
        elif isinstance(obj, (np.void)):
            return None
        return json.JSONEncoder.default(self, obj)


# LOAD & DUMP
def dump(data, f, **kwargs):
    def dump_pkl(data, pth, **kwargs):
        pickle.dump(data, open(pth, 'wb'))

    def dump_json(data, pth, **kwargs):
        # 处理 DataFrame 对象
        if isinstance(data, pd.DataFrame):
            # 转换为 records 格式（列表格式）
            data = data.to_dict('records')
        json.dump(data, open(pth, 'w'), indent=4, ensure_ascii=False, cls=NumpyEncoder)

    def dump_jsonl(data, f, **kwargs):
        lines = [json.dumps(x, ensure_ascii=False, cls=NumpyEncoder) for x in data]
        with open(f, 'w', encoding='utf8') as fout:
            fout.write('\n'.join(lines))

    def dump_xlsx(data, f, **kwargs):
        with pd.ExcelWriter(
            f,
            engine='xlsxwriter',
            engine_kwargs={'options': {'strings_to_formulas': False, 'strings_to_urls': False}},
        ) as writer:
            data, overflow = _split_xlsx_overflow(data)
            data.to_excel(writer, index=False)
            if overflow is not None:
                overflow.to_excel(writer, sheet_name=XLSX_OVERFLOW_SHEET, index=False)
                writer.sheets[XLSX_OVERFLOW_SHEET].hide()

    def dump_csv(data, f, quoting=csv.QUOTE_ALL):
        data.to_csv(f, index=False, encoding='utf-8', quoting=quoting)

    def dump_tsv(data, f, quoting=csv.QUOTE_ALL):
        data.to_csv(f, sep='\t', index=False, encoding='utf-8', quoting=quoting)

    handlers = dict(pkl=dump_pkl, json=dump_json, jsonl=dump_jsonl, xlsx=dump_xlsx, csv=dump_csv, tsv=dump_tsv)
    suffix = f.split('.')[-1]
    try:
        return handlers[suffix](data, f, **kwargs)
    except Exception:
        # if dump failed, fallback to pkl format
        pkl_file = f.rsplit('.', 1)[0] + '.pkl'
        logger.warning(f'Failed to dump to {suffix} format, falling back to pkl: {pkl_file}')
        return dump_pkl(data, pkl_file, **kwargs)


def get_pred_file_format():
    pred_format = os.getenv('PRED_FORMAT', '').lower()
    if pred_format == '':
        return 'xlsx'  # default format
    else:
        assert pred_format in ['tsv', 'xlsx', 'json'], f'Unsupported PRED_FORMAT {pred_format}'
        return pred_format


def get_eval_file_format():
    eval_format = os.getenv('EVAL_FORMAT', '').lower()
    if eval_format == '':
        return 'csv'  # default format
    else:
        assert eval_format in ['csv', 'json'], f'Unsupported EVAL_FORMAT {eval_format}'
        return eval_format


def get_pred_file_path(work_dir, model_name, dataset_name, use_env_format=True):
    if use_env_format:
        file_format = get_pred_file_format()
        if file_format == 'xlsx':
            return osp.join(work_dir, f'{model_name}_{dataset_name}.xlsx')
        elif file_format == 'tsv':
            return osp.join(work_dir, f'{model_name}_{dataset_name}.tsv')
        elif file_format == 'json':
            return osp.join(work_dir, f'{model_name}_{dataset_name}.json')
    else:
        # default
        return osp.join(work_dir, f'{model_name}_{dataset_name}.xlsx')


def get_eval_file_path(eval_file, judge_model, use_env_format=True):
    suffix = eval_file.split('.')[-1]
    if use_env_format:
        file_format = get_eval_file_format()
        if file_format == 'csv':
            return eval_file.replace(f'.{suffix}', f'_{judge_model}.csv')
        elif file_format == 'json':
            return eval_file.replace(f'.{suffix}', f'_{judge_model}.json')
    else:
        # default
        return eval_file.replace(f'.{suffix}', f'_{judge_model}.xlsx')


def _should_convert_to_dataframe(data):
    if not isinstance(data, dict):
        return False
    if not data:
        return False
    if 'columns' in data and 'data' in data:
        return True
    values = list(data.values())
    if all(not isinstance(v, (list, dict)) for v in values):
        return False
    if any(isinstance(v, list) for v in values):
        lists = [v for v in values if isinstance(v, list)]
        if lists and all(len(lst) == len(lists[0]) for lst in lists):
            return True

    return False


def load(f, fmt=None):
    def load_pkl(pth):
        return pickle.load(open(pth, 'rb'))

    def load_json(pth):
        return json.load(open(pth, 'r', encoding='utf-8'))

    def load_jsonl(f):
        lines = open(f, encoding='utf-8').readlines()
        lines = [x.strip() for x in lines]
        if lines[-1] == '':
            lines = lines[:-1]
        data = [json.loads(x) for x in lines]
        return data

    def load_csv(f):
        return pd.read_csv(f, keep_default_na=False, na_values=[''])

    def load_tsv(f):
        return pd.read_csv(f, sep='\t', keep_default_na=False, na_values=[''])

    def load_parquet(f):
        return pd.read_parquet(f)

    import validators
    if validators.url(f):
        remote = urlsplit(f)
        filename = osp.basename(remote.path)
        if remote.query or remote.fragment:
            stem, extension = osp.splitext(filename)
            identity = hashlib.sha256(f.encode('utf-8')).hexdigest()
            filename = f'{stem}_{identity}{extension}'
        tgt = osp.join(LMUDataRoot(), 'files', filename)
        if not osp.exists(tgt):
            os.makedirs(osp.dirname(tgt), exist_ok=True)
            download_file(f, tgt)
        f = tgt

    handlers = dict(
        pkl=load_pkl, json=load_json, jsonl=load_jsonl, xlsx=_load_xlsx,
        csv=load_csv, tsv=load_tsv, parquet=load_parquet
    )
    if fmt is not None:
        return handlers[fmt](f)

    suffix = f.split('.')[-1]
    return handlers[suffix](f)


def download_file(url, filename=None):
    import urllib.request

    from tqdm import tqdm

    class DownloadProgressBar(tqdm):
        def update_to(self, b=1, bsize=1, tsize=None):
            if tsize is not None:
                self.total = tsize
            self.update(b * bsize - self.n)

    if filename is None:
        filename = url.split('/')[-1]

    try:
        with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=url.split('/')[-1]) as t:
            urllib.request.urlretrieve(url, filename=filename, reporthook=t.update_to)
    except Exception as e:
        import logging
        logging.warning(f'{type(e)}: {e}')
        # Handle Failed Downloads from huggingface.co
        if 'huggingface.co' in url:
            url_new = url.replace('huggingface.co', 'hf-mirror.com')
            try:
                download_file(url_new, filename)
                return filename
            except Exception as e:
                logging.warning(f'{type(e)}: {e}')
                raise Exception(f'Failed to download {url}')
        else:
            raise Exception(f'Failed to download {url}')

    return filename


def ls(dirname='.', match=[], mode='all', level=1):
    if isinstance(level, str):
        assert '+' in level
        level = int(level[:-1])
        res = []
        for i in range(1, level + 1):
            res.extend(ls(dirname, match=match, mode='file', level=i))
        return res

    if dirname == '.':
        ans = os.listdir(dirname)
    else:
        ans = [osp.join(dirname, x) for x in os.listdir(dirname)]
    assert mode in ['all', 'dir', 'file']
    assert level >= 1 and isinstance(level, int)
    if level == 1:
        if isinstance(match, str):
            match = [match]
        for m in match:
            if len(m) == 0:
                continue
            if m[0] != '!':
                ans = [x for x in ans if m in x]
            else:
                ans = [x for x in ans if m[1:] not in x]
        if mode == 'dir':
            ans = [x for x in ans if osp.isdir(x)]
        elif mode == 'file':
            ans = [x for x in ans if not osp.isdir(x)]
        return ans
    else:
        dirs = [x for x in ans if osp.isdir(x)]
        res = []
        for d in dirs:
            res.extend(ls(d, match=match, mode=mode, level=level - 1))
        return res


def mrlines(fname, sp='\n'):
    f = open(fname).read().split(sp)
    while f != [] and f[-1] == '':
        f = f[:-1]
    return f


def mwlines(lines, fname):
    with open(fname, 'w') as fout:
        fout.write('\n'.join(lines))


def md5(s):
    hash = hashlib.new('md5')
    if osp.exists(s):
        with open(s, 'rb') as f:
            for chunk in iter(lambda: f.read(2**20), b''):
                hash.update(chunk)
    else:
        hash.update(s.encode('utf-8'))
    return str(hash.hexdigest())


def last_modified(pth):
    stamp = osp.getmtime(pth)
    m_ti = time.ctime(stamp)
    t_obj = time.strptime(m_ti)
    t = time.strftime('%Y%m%d%H%M%S', t_obj)[2:]
    return t


def _mime_from_pillow(path):
    from PIL import Image

    try:
        with Image.open(path) as image:
            return Image.MIME.get(image.format, 'unknown')
    except Exception:
        return 'unknown'


def parse_file(s, **kwargs):
    """Parse media values, using local paths as the audio intermediate protocol."""
    from .audio import (UnsupportedAudioSourceError, audio_mime_type, infer_audio_mime_type,
                        resolve_media_source)

    audio_max_file_size = kwargs.get('audio_max_file_size')
    probe_remote_audio = kwargs.get('probe_remote_audio', False)

    def resolve_audio(value):
        path = resolve_media_source(value, max_file_size=audio_max_file_size)
        return audio_mime_type(path, default=None), path

    if osp.exists(s) and s != '.':
        assert osp.isfile(s)
        suffix = osp.splitext(s)[1].lower()
        # 添加对webp的支持
        if suffix == '.webp':
            return ('image/webp', s)
        audio_mime = infer_audio_mime_type(s)
        if audio_mime is not None:
            return resolve_audio(s)
        mime = mimetypes.types_map.get(suffix, 'unknown')
        if mime == 'unknown':
            mime = _mime_from_pillow(s)
        return (mime, s)
    elif s.startswith('data:image/'):
        # To be compatible with OPENAI base64 format
        content = s[11:]
        mime = content.split(';')[0]
        content = ';'.join(content.split(';')[1:])
        dname = osp.join(LMUDataRoot(), 'files')
        assert content.startswith('base64,')
        b64 = content[7:]
        os.makedirs(dname, exist_ok=True)
        tgt = osp.join(dname, md5(b64) + '.png')
        decode_base64_to_image_file(b64, tgt)
        return parse_file(tgt)
    elif s.lower().startswith('data:audio/'):
        audio_mime = infer_audio_mime_type(s)
        if audio_mime is not None:
            return resolve_audio(s)
        return (None, s)
    elif validators.url(s):
        suffix = osp.splitext(urlsplit(s).path)[1].lower()
        if infer_audio_mime_type(s) is not None:
            return resolve_audio(s)
        mime = 'image/webp' if suffix == '.webp' else mimetypes.types_map.get(suffix)
        if mime is not None:
            dname = osp.join(LMUDataRoot(), 'files')
            os.makedirs(dname, exist_ok=True)
            tgt = osp.join(dname, md5(s) + suffix)
            download_file(s, tgt)
            return (mime, tgt)
        elif probe_remote_audio:
            try:
                return resolve_audio(s)
            except UnsupportedAudioSourceError:
                return 'url', s
        else:
            return ('url', s)

    else:
        return (None, s)


def file_size(f, unit='GB'):
    stats = os.stat(f)
    div_map = {
        'GB': 2 ** 30,
        'MB': 2 ** 20,
        'KB': 2 ** 10,
    }
    return stats.st_size / div_map[unit]


def parquet_to_tsv(file_path):
    data = pd.read_parquet(file_path)
    pth = '/'.join(file_path.split('/')[:-1])
    data_name = file_path.split('/')[-1].split('.')[0]
    data.to_csv(osp.join(pth, f'{data_name}.tsv'), sep='\t', index=False)


def build_eval_id():
    return 'T' + datetime.datetime.now().strftime('%Y%m%d-%H%M%S')


def is_eval_run_id(eval_id):
    return bool(NEW_EVAL_ID_PATTERN.match(eval_id) or LEGACY_EVAL_ID_PATTERN.match(eval_id))


def _dataset_shadow_names(dataset_name):
    from vlmeval.dataset import SUPPORTED_DATASETS

    return [d for d in SUPPORTED_DATASETS if d.startswith(dataset_name) and d != dataset_name]


def _filter_shadow_dataset_files(files, model_name, dataset_name):
    shadow_names = _dataset_shadow_names(dataset_name)
    if not shadow_names:
        return files

    filtered = []
    for file_path in files:
        base = osp.basename(file_path)
        skip = False
        for shadow_name in shadow_names:
            if f'{model_name}_{shadow_name}' in base or f'_{shadow_name}.' in base or f'_{shadow_name}_' in base:
                skip = True
                break
        if not skip:
            filtered.append(file_path)
    return filtered


def list_eval_run_dirs(root_dir, current_run_dir=None):
    if not osp.isdir(root_dir):
        return []

    run_dirs = []
    current_run_dir = osp.abspath(current_run_dir) if current_run_dir is not None else None
    for entry in os.listdir(root_dir):
        path = osp.join(root_dir, entry)
        if not osp.isdir(path) or not is_eval_run_id(entry):
            continue
        if current_run_dir is not None and osp.abspath(path) == current_run_dir:
            continue
        run_dirs.append(path)
    run_dirs.sort(key=osp.getmtime, reverse=True)
    return run_dirs


def find_prediction_files(run_dir, model_name, dataset_name):
    if not osp.isdir(run_dir):
        return []
    files = ls(run_dir, match=f'{model_name}_{dataset_name}.', mode='file')
    files = _filter_shadow_dataset_files(files, model_name, dataset_name)
    return sorted(files)


def _status_commit(run_dir, status=None):
    status = status or {}
    commit = status.get('commit')
    if commit:
        return str(commit)
    match = LEGACY_EVAL_ID_PATTERN.match(osp.basename(run_dir))
    if match:
        return match.group(1)
    return None


def _prediction_table(pred_file):
    try:
        data = load(pred_file)
    except Exception as err:
        logger.warning(f'Failed to load prediction file {pred_file}: {err}')
        return None

    if isinstance(data, pd.DataFrame):
        frame = data
    elif isinstance(data, list):
        frame = pd.DataFrame(data)
    elif isinstance(data, dict):
        if not _should_convert_to_dataframe(data):
            return None
        if 'columns' in data and 'data' in data:
            frame = pd.DataFrame(data['data'], columns=data['columns'])
        else:
            frame = pd.DataFrame(data)
    else:
        return None

    if 'index' not in frame or 'prediction' not in frame:
        return None
    return frame


def load_prediction_file(pred_file):
    """Load a prediction table from any supported file format."""
    frame = _prediction_table(pred_file)
    if frame is None:
        raise ValueError(f'Invalid prediction table: {pred_file}')
    return frame


def copy_prediction_file(src_file, dst_file):
    os.makedirs(osp.dirname(dst_file), exist_ok=True)
    src_suffix = osp.splitext(src_file)[1].lower()
    dst_suffix = osp.splitext(dst_file)[1].lower()
    if src_suffix == dst_suffix:
        shutil.copy2(src_file, dst_file)
        return True

    frame = _prediction_table(src_file)
    if frame is None:
        logger.warning(
            f'Can not convert prediction file {src_file} to target format {dst_suffix}, reuse skipped.'
        )
        return False
    dump(frame, dst_file)
    if osp.exists(dst_file):
        return True
    logger.warning(
        f'Failed to materialize converted prediction file at {dst_file}, reuse skipped.'
    )
    return False


def is_prediction_complete(pred_file, dataset_indices, retry_failed=True):
    if not osp.exists(pred_file):
        return False
    frame = _prediction_table(pred_file)
    if frame is None:
        return False

    finished = {
        str(idx): pred
        for idx, pred in zip(frame['index'], frame['prediction'])
    }
    if retry_failed:
        finished = {k: v for k, v in finished.items() if INFER_FAIL_MSG not in str(v)}
    return all(str(idx) in finished for idx in dataset_indices)


def get_infer_aux_file_names(model_name,
                             dataset_name,
                             dataset,
                             result_file_base,
                             world_size=1) -> set:
    infer_aux = {f'{model_name}_{dataset_name}_checkpoint.pkl'}

    if dataset.MODALITY == 'VIDEO':
        packstr = 'pack' if getattr(dataset, 'pack', False) else 'nopack'
        if getattr(dataset, 'nframe', 0) > 0:
            video_prefix = f'{model_name}_{dataset_name}_{dataset.nframe}frame_{packstr}'
        else:
            video_prefix = f'{model_name}_{dataset_name}_{dataset.fps}fps_{packstr}'
        infer_aux.add(f'{video_prefix}_checkpoint.pkl')
        infer_aux.add(f'{video_prefix}_structs.pkl')

        result_stem = osp.splitext(result_file_base)[0]
        for rank in range(world_size):
            infer_aux.add(f'{rank}{world_size}_{result_stem}.pkl')
    else:
        for rank in range(world_size):
            infer_aux.add(f'{rank}{world_size}_{dataset_name}.pkl')
    return infer_aux


def select_reuse_run(
    pred_root_meta,
    eval_id,
    model_name,
    dataset_name,
    result_file,
    infer_aux_file_names,
):
    current_run_dir = osp.join(pred_root_meta, eval_id)
    run_dirs = list_eval_run_dirs(pred_root_meta, current_run_dir=current_run_dir)

    candidates = []
    for run_dir in run_dirs:
        status = _load_run_status_for_reuse(run_dir)
        prediction_files = find_prediction_files(run_dir, model_name, dataset_name)
        prediction_file = None
        if prediction_files:
            exact_name = osp.basename(result_file)
            exact_match = [x for x in prediction_files if osp.basename(x) == exact_name]
            prediction_file = exact_match[0] if exact_match else prediction_files[0]
            if len(prediction_files) > 1:
                logger.warning(
                    f'Multiple prediction candidates in {run_dir}: '
                    f'{prediction_files}. Will use {prediction_file}'
                )

        infer_aux_files = [
            osp.join(run_dir, file_name)
            for file_name in infer_aux_file_names
            if osp.exists(osp.join(run_dir, file_name))
        ]
        if prediction_file is None and not infer_aux_files:
            continue

        item = dict(
            run_dir=run_dir,
            status=status,
            prediction_file=prediction_file,
            infer_aux_files=infer_aux_files,
        )
        candidates.append(item)

    return candidates[0] if len(candidates) else None


def _load_run_status_for_reuse(run_dir):
    status_file = Path(run_dir) / RUN_STATUS_NAME
    if not status_file.exists():
        return {}
    try:
        data = load(str(status_file))
    except Exception as err:
        logger.warning(f'Failed to load run status from {status_file}: {err}')
        return {}
    return data if isinstance(data, dict) else {}


def fetch_aux_files(eval_file):
    file_root = osp.dirname(eval_file)
    file_name = osp.basename(eval_file)

    eval_id = osp.basename(file_root)
    if is_eval_run_id(eval_id):
        model_name = osp.basename(osp.dirname(file_root))
    else:
        model_name = eval_id

    dataset_name = osp.splitext(file_name)[0][len(model_name) + 1:]
    fs = ls(file_root, match=f'{model_name}_{dataset_name}', mode='file')
    fs = [f for f in fs if not f.endswith(('_trace.jsonl', '_usage_summary.json'))]
    return _filter_shadow_dataset_files(fs, model_name, dataset_name)


def get_file_extension(file_path):
    return file_path.split('.')[-1]


def get_intermediate_file_path(eval_file, suffix, target_format=None):
    original_ext = get_file_extension(eval_file)

    def ends_with_list(s, lst):
        for item in lst:
            if s.endswith(item):
                return True
        return False

    if target_format is None:
        if ends_with_list(suffix, ['_tmp', '_response', '_processed']):
            target_format = 'pkl'
        elif ends_with_list(suffix, ['_rating', '_config', '_meta']):
            target_format = 'json'
        elif ends_with_list(suffix, ['_acc', '_fine', '_metrics']):
            target_format = get_eval_file_format()
        else:
            target_format = get_pred_file_format()

    return eval_file.replace(f'.{original_ext}', f'{suffix}.{target_format}')


def get_composite_child_eval_file(eval_file, child_name):
    path = Path(eval_file)
    stem = path.stem
    child_stem = f'_{stem}_SUB_{child_name}'
    return str(path.with_name(f'{child_stem}{path.suffix}'))


def prepare_reuse_files(
    pred_root_meta,
    eval_id,
    model_name,
    dataset_name,
    dataset,
    result_file,
    reuse,
    reuse_aux,
    retry_failed=True,
    judge_model=None,
    world_size=1,
):
    work_dir = osp.join(pred_root_meta, eval_id)
    os.makedirs(work_dir, exist_ok=True)
    context = dict(
        source_eval_id=None,
        prediction_complete=False,
    )
    if not reuse:
        return context

    infer_aux_file_names = get_infer_aux_file_names(
        model_name=model_name,
        dataset_name=dataset_name,
        dataset=dataset,
        result_file_base=osp.basename(result_file),
        world_size=world_size,
    )
    source = select_reuse_run(
        pred_root_meta=pred_root_meta,
        eval_id=eval_id,
        model_name=model_name,
        dataset_name=dataset_name,
        result_file=result_file,
        infer_aux_file_names=infer_aux_file_names,
    )
    if source is None:
        return context

    context['source_eval_id'] = osp.basename(source['run_dir'])

    if os.environ.get('VLME_TRACE_USAGE') == '1':
        from vlmeval.api import telemetry
        telemetry.reuse_traces(source['run_dir'], work_dir, model_name, dataset_name)

    src_prediction_file = source['prediction_file']
    if src_prediction_file is not None and copy_prediction_file(src_prediction_file, result_file):
        logger.info(f'--reuse is set, will reuse prediction file {src_prediction_file}')

    if reuse_aux in ['infer', 'all']:
        for src_file in source['infer_aux_files']:
            dst_file = osp.join(work_dir, osp.basename(src_file))
            shutil.copy2(src_file, dst_file)
            logger.info(f'--reuse-aux={reuse_aux}, will reuse inference auxiliary file {src_file}')

    context['prediction_complete'] = is_prediction_complete(
        result_file,
        dataset_indices=list(dataset.data['index']),
        retry_failed=retry_failed,
    )

    source_dataset_status = source['status'].get('datasets', {}).get(dataset_name, {})
    source_judge_model = source_dataset_status.get('judge_model')
    if (
        reuse_aux == 'all'
        and judge_model is not None
        and context['prediction_complete']
        and src_prediction_file is not None
        and source_judge_model == judge_model
    ):
        infer_model_aux = {
            file_name
            for file_name in infer_aux_file_names
            if file_name.startswith(f'{model_name}_{dataset_name}_')
        }
        all_aux_files = fetch_aux_files(src_prediction_file)
        for src_file in all_aux_files:
            base = osp.basename(src_file)
            if base == osp.basename(src_prediction_file) or base in infer_model_aux:
                continue
            dst_file = osp.join(work_dir, base)
            shutil.copy2(src_file, dst_file)
            logger.info(f'--reuse-aux=all, will reuse evaluation auxiliary file {src_file}')
        _copy_eval_run_dir(src_prediction_file, result_file, work_dir, reuse_aux)
    return context


def eval_run_dir_name(prediction_file):
    """Name of the directory holding a repeated dataset's per-run files, given its eval file."""
    return f'{osp.splitext(osp.basename(prediction_file))[0]}_runs'


def _copy_eval_run_dir(src_prediction_file, dst_prediction_file, work_dir, reuse_aux):
    """Carry a repeated dataset's per-run evaluation files over to the new run.

    ``RepeatedDataset.evaluate`` writes each single run's files -- including the judge cache the
    wrapped dataset produced -- into a directory beside the prediction file. ``fetch_aux_files``
    only lists files in that directory's parent, so without this step ``--reuse-aux=all`` brings
    the predictions back but not the judging, and every run of the evaluation is paid for again.
    The files are copied rather than merged because the run directory is wholly derived from the
    prediction file it belongs to; a cache inside it is keyed by content, so entries for samples
    that changed are simply not hit.
    """
    src_dir = osp.join(osp.dirname(src_prediction_file), eval_run_dir_name(src_prediction_file))
    if not osp.isdir(src_dir):
        return
    dst_dir = osp.join(work_dir, eval_run_dir_name(dst_prediction_file))
    shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)
    logger.info(f'--reuse-aux={reuse_aux}, will reuse repeated-run evaluation files from {src_dir}')
