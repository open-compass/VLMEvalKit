import hashlib
import json
import os
import os.path as osp
import shutil
import subprocess
import tempfile

import pandas as pd

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, get_logger, load
from vlmeval.smp.audio import AUDIO_FORMAT_REGISTRY, AudioNormalizationError, detect_audio_format
from .audio_base import AudioBaseDataset, atomic_write_audio_file, audio_read_ok
from .utils import omnibench as ob_utils

PARQUET_BATCH_SIZE = 64

logger = get_logger(__name__)


def _sha256_file(path, chunk_size=4 * 1024 * 1024):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _file_lock(lock_path):
    from filelock import FileLock

    return FileLock(lock_path)


def _read_tsv(tsv_path):
    return pd.read_csv(tsv_path, sep='\t', dtype=str, keep_default_na=False)


def _clean_text(value):
    if value is None:
        return ''
    if isinstance(value, float) and value != value:
        return ''
    text = str(value)
    text = text.replace('\r\n', ' ').replace('\r', ' ').replace('\n', ' ').replace('\t', ' ')
    return ' '.join(text.split())


def _bytes_from_cell(cell, field_name, sample_id):
    payload = cell.get('bytes') if isinstance(cell, dict) else cell
    if isinstance(payload, (bytes, bytearray)) and len(payload) > 0:
        return bytes(payload)
    raise ValueError(f'{sample_id}: missing or empty {field_name} bytes')


def _transcode_bytes_to_wav(audio_bytes, src_ext):
    """Normalize non-standard audio payloads (e.g. M4A or truncated MP3) to PCM WAV via ffmpeg."""
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise RuntimeError(
            'ffmpeg is required to normalize non-standard OmniBench audio payloads (M4A / incomplete MP3) to WAV.')
    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = osp.join(tmpdir, f'input{src_ext}')
        dst_path = osp.join(tmpdir, 'output.wav')
        with open(src_path, 'wb') as f:
            f.write(audio_bytes)
        result = subprocess.run(
            [
                ffmpeg,
                '-nostdin',
                '-hide_banner',
                '-loglevel',
                'error',
                '-y',
                '-i',
                src_path,
                '-vn',
                '-c:a',
                'pcm_s16le',
                dst_path,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=120,
        )
        if result.returncode != 0 or not osp.isfile(dst_path) or osp.getsize(dst_path) <= 44:
            err = result.stderr.decode('utf-8', errors='replace').strip()
            raise ValueError(f'ffmpeg failed to normalize OmniBench audio ({src_ext}): {err}')
        with open(dst_path, 'rb') as f:
            return f.read()


def _atomic_write_bytes(dest_path, payload: bytes):
    tmp_path = f'{dest_path}.{os.getpid()}.tmp'
    try:
        with open(tmp_path, 'wb') as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, dest_path)
    except BaseException:
        if osp.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _atomic_write_text(dest_path, text: str):
    _atomic_write_bytes(dest_path, text.encode('utf-8'))


def _atomic_dump(frame, dest_path):
    tmp_tsv = f'{dest_path}.{os.getpid()}.tmp.tsv'
    try:
        dump(frame, tmp_tsv)
        os.replace(tmp_tsv, dest_path)
    except BaseException:
        if osp.exists(tmp_tsv):
            try:
                os.remove(tmp_tsv)
            except OSError:
                pass
        raise


def _load_eval_frame(eval_file):
    ext = osp.splitext(eval_file)[1].lower()
    if ext == '.tsv':
        data = _read_tsv(eval_file)
    elif ext in ('.xlsx', '.json'):
        data = load(eval_file)
    else:
        raise ValueError(f'Unsupported evaluation file format: {eval_file}')
    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)
    return data.reset_index(drop=True)


def _sample_paths(paths):
    paths = list(paths)
    n = len(paths)
    mid = n // 2
    picked = paths[:10] + paths[max(0, mid - 2):mid + 3] + paths[-10:]
    seen = set()
    out = []
    for p in picked:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def _image_read_ok(path):
    try:
        from PIL import Image

        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def _is_safe_rel(path):
    if not isinstance(path, str) or not path:
        return False
    if osp.isabs(path) or path.startswith('~') or path.startswith('/') or path.startswith('\\'):
        return False
    parts = path.replace('\\', '/').split('/')
    return '..' not in parts


def _resolve_inside(root, rel):
    real_root = osp.realpath(root)
    real_dest = osp.realpath(osp.join(root, rel))
    if osp.commonpath([real_root, real_dest]) != real_root:
        raise ValueError(f'Refusing to write outside of {root}: {rel}')
    return real_dest


class OmniBenchDataset(AudioBaseDataset):
    """OmniBench: tri-modal (image + audio + text) multiple-choice benchmark.

    References:
        - Paper: OmniBench: Towards The Future of Universal Omni-Language Models (arXiv:2409.15272).
        - Data: Hugging Face dataset ``m-a-p/OmniBench@84dc3923e0`` (pinned revision, SHA-256 verified parquet shards).
        - Official evaluation code: ``multimodal-art-projection/OmniBench@1f14e7f49c9a06ff21804d8b5a5c87a116a94361``.

    Licensing note: the upstream repositories do not ship a LICENSE file, so no dataset license is asserted here.
    Users are responsible for checking the terms of use of the upstream data. The answer-extraction logic in
    ``vlmeval/dataset/utils/omnibench.py`` is ported from the MMMU parser (Apache-2.0).

    Prompt layout: every sample is emitted as an ordered message ``[image, audio, text]``. Image and audio entries
    are passed through untouched as ``dict(type='image', ...)`` / ``dict(type='audio', ...)`` so that models which
    already accept interleaved image + audio inputs work without any core-code edits (zero-core-edit passthrough).

    Audio format handling: some upstream audio payloads are M4A/AAC containers despite being labelled otherwise
    (see upstream Issue #7). The real container is therefore detected from the magic bytes via
    ``detect_audio_format`` and the file extension is taken from ``AUDIO_FORMAT_REGISTRY`` rather than trusting
    any upstream filename, so downstream decoders receive a correctly-suffixed file.
    """

    TYPE = 'MCQ'
    MODALITY = 'AUDIO'

    HF_DATASET = 'm-a-p/OmniBench'
    HF_REVISION = '84dc3923e0f64b3c5926b32d2b08066cf67b3d15'
    EXPECTED_ROWS = 1142
    PARQUET_FILES = [
        ('data/train-00000-of-00003.parquet', 'ebcd8bcc87f6a674a89f7f20da94ef6ffab0bdb2980b7ce17f11a7374aaf2fa1'),
        ('data/train-00001-of-00003.parquet', '7f7253c320e826549a28368617e410ef8c5d920cd00692a963787526146ebed1'),
        ('data/train-00002-of-00003.parquet', '9985095d91e28c7ee99f117e806de92c6b7a440f3523eb91a80454388747e319'),
    ]
    TSV_COLUMNS = [
        'index', 'audio_path', 'image_path', 'question', 'choices', 'answer', 'answer_text', 'audio_type', 'task_type'
    ]

    @classmethod
    def supported_datasets(cls):
        return ['OmniBench']

    # ------------------------------------------------------------------ #
    # Data preparation
    # ------------------------------------------------------------------ #
    def _fingerprint(self, dataset):
        payload = json.dumps(
            {
                'dataset': dataset,
                'revision': self.HF_REVISION,
                'parquet_files': [[name, sha] for name, sha in self.PARQUET_FILES],
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode('utf-8')).hexdigest()

    def load_data(self, dataset):
        data_root = LMUDataRoot()
        tsv_path = osp.join(data_root, f'{dataset}.tsv')
        self.data_path = tsv_path
        audio_dir = osp.join(data_root, 'audios', dataset)
        if not self._cache_is_complete(dataset, audio_dir, tsv_path):
            os.makedirs(audio_dir, exist_ok=True)
            with _file_lock(osp.join(audio_dir, '.omnibench.lock')):
                self._download_and_convert(dataset, audio_dir, tsv_path)
        data = _read_tsv(tsv_path)
        self._validate_loaded_frame(data)
        return data

    def _cache_is_complete(self, dataset, audio_dir, tsv_path):
        sentinel = osp.join(audio_dir, '.extracted')
        if not (osp.isfile(sentinel) and osp.isfile(tsv_path)):
            return False
        try:
            with open(sentinel, 'r', encoding='utf-8') as f:
                if f.read().strip() != self._fingerprint(dataset):
                    return False
            data = _read_tsv(tsv_path)
            if len(data) != self.EXPECTED_ROWS:
                return False
            self._validate_loaded_frame(data)
            audio_paths = [osp.join(audio_dir, p) for p in data['audio_path']]
            image_paths = [osp.join(audio_dir, p) for p in data['image_path']]
            if not all(osp.isfile(p) for p in audio_paths + image_paths):
                return False
            if not all(audio_read_ok(p) for p in _sample_paths(audio_paths)):
                return False
            if not all(_image_read_ok(p) for p in _sample_paths(image_paths)):
                return False
        except Exception as err:
            logger.warning(f'OmniBench cache check failed, will rebuild: {err}')
            return False
        return True

    def _convert_row(self, row, audio_dir):
        raw_idx = int(row['index'])
        sample_id = f'omnibench_{raw_idx:04d}'

        audio_bytes = _bytes_from_cell(row.get('audio'), 'audio', sample_id)
        fmt = detect_audio_format(audio_bytes)
        if fmt not in AUDIO_FORMAT_REGISTRY:
            raise ValueError(f'{sample_id}: unsupported audio format {fmt!r}')
        ext = AUDIO_FORMAT_REGISTRY[fmt].extension
        # M4A containers (9 upstream Issue #7 samples) are not decodable by libsndfile/vLLM directly;
        # likewise 73 upstream MP3s carry incomplete containers rejected by strict decoders. Normalize
        # both transparently to PCM WAV so all 1,142 samples pass strict publication and inference checks.
        if fmt == 'm4a':
            wav_bytes = _transcode_bytes_to_wav(audio_bytes, ext)
            audio_rel = f'audio/{sample_id}.wav'
            audio_dest = _resolve_inside(audio_dir, audio_rel)
            atomic_write_audio_file(audio_dest, lambda f, b=wav_bytes: f.write(b))
        else:
            audio_rel = f'audio/{sample_id}{ext}'
            audio_dest = _resolve_inside(audio_dir, audio_rel)
            try:
                atomic_write_audio_file(audio_dest, lambda f, b=audio_bytes: f.write(b))
            except AudioNormalizationError:
                wav_bytes = _transcode_bytes_to_wav(audio_bytes, ext)
                audio_rel = f'audio/{sample_id}.wav'
                audio_dest = _resolve_inside(audio_dir, audio_rel)
                atomic_write_audio_file(audio_dest, lambda f, b=wav_bytes: f.write(b))

        image_bytes = _bytes_from_cell(row.get('image'), 'image', sample_id)
        img_ext = ob_utils.detect_image_ext(image_bytes)
        image_rel = f'image/{sample_id}{img_ext}'
        img_dest = _resolve_inside(audio_dir, image_rel)
        _atomic_write_bytes(img_dest, image_bytes)

        options = ob_utils.parse_choices(row.get('options'))
        if not options or len(options) > len(ob_utils.ALL_CHOICES):
            raise ValueError(f'{sample_id}: invalid options {options!r}')

        raw_answer = row.get('answer')
        if raw_answer is None:
            raise ValueError(f'{sample_id}: missing answer')
        answer_text = str(raw_answer)
        if answer_text in options:
            answer_letter = ob_utils.ALL_CHOICES[options.index(answer_text)]
        else:
            stripped = [str(opt).strip() for opt in options]
            if answer_text.strip() not in stripped:
                raise ValueError(f'{sample_id}: answer {answer_text!r} not found in options {options!r}')
            answer_letter = ob_utils.ALL_CHOICES[stripped.index(answer_text.strip())]

        question = _clean_text(row.get('question'))
        if not question:
            raise ValueError(f'{sample_id}: empty question')

        audio_type = _clean_text(row.get('audio type')).lower()
        task_type = _clean_text(row.get('task type'))

        return {
            'index': sample_id,
            'audio_path': audio_rel,
            'image_path': image_rel,
            'question': question,
            'choices': json.dumps(list(options), ensure_ascii=False),
            'answer': answer_letter,
            'answer_text': _clean_text(answer_text),
            'audio_type': audio_type,
            'task_type': task_type,
        }

    def _download_and_convert(self, dataset, audio_dir, tsv_path):
        if self._cache_is_complete(dataset, audio_dir, tsv_path):
            return

        sentinel = osp.join(audio_dir, '.extracted')
        if osp.exists(sentinel):
            os.remove(sentinel)

        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download

        os.makedirs(osp.join(audio_dir, 'audio'), exist_ok=True)
        os.makedirs(osp.join(audio_dir, 'image'), exist_ok=True)

        records = []
        seen = set()
        for filename, expected_sha in self.PARQUET_FILES:
            local_path = hf_hub_download(
                repo_id=self.HF_DATASET,
                filename=filename,
                repo_type='dataset',
                revision=self.HF_REVISION,
            )
            actual_sha = _sha256_file(local_path)
            if actual_sha != expected_sha:
                raise ValueError(f'SHA-256 mismatch for {filename}: expected {expected_sha}, got {actual_sha}')
            logger.info(f'OmniBench: converting {filename}')
            parquet = pq.ParquetFile(local_path)
            for batch in parquet.iter_batches(batch_size=PARQUET_BATCH_SIZE):
                for row in batch.to_pylist():
                    record = self._convert_row(row, audio_dir)
                    if record['index'] in seen:
                        raise ValueError(f'Duplicate OmniBench index: {record["index"]}')
                    seen.add(record['index'])
                    records.append(record)

        if len(records) != self.EXPECTED_ROWS:
            raise ValueError(f'OmniBench: expected {self.EXPECTED_ROWS} rows, got {len(records)}')

        audio_paths = [osp.join(audio_dir, r['audio_path']) for r in records]
        image_paths = [osp.join(audio_dir, r['image_path']) for r in records]
        missing = [p for p in audio_paths + image_paths if not osp.isfile(p)]
        if missing:
            raise FileNotFoundError(f'OmniBench: {len(missing)} media files missing, e.g. {missing[:3]}')

        audio_check = _sample_paths(audio_paths)
        audio_check_set = set(audio_check)
        for p in audio_paths:
            if not p.lower().endswith('.mp3') and p not in audio_check_set:
                audio_check.append(p)
                audio_check_set.add(p)
        bad_audio = [p for p in audio_check if not audio_read_ok(p)]
        if bad_audio:
            raise ValueError(f'OmniBench: {len(bad_audio)} audio files failed to decode, e.g. {bad_audio[:3]}')

        bad_images = [p for p in _sample_paths(image_paths) if not _image_read_ok(p)]
        if bad_images:
            raise ValueError(f'OmniBench: {len(bad_images)} images failed to verify, e.g. {bad_images[:3]}')

        frame = pd.DataFrame(records, columns=self.TSV_COLUMNS)
        _atomic_dump(frame, tsv_path)
        _atomic_write_text(sentinel, self._fingerprint(dataset))
        logger.info(f'OmniBench: wrote {len(frame)} rows to {tsv_path}')

    def _validate_loaded_frame(self, data):
        missing_cols = [c for c in self.TSV_COLUMNS if c not in data.columns]
        if missing_cols:
            raise ValueError(f'OmniBench TSV missing columns: {missing_cols}')
        if len(data) != self.EXPECTED_ROWS:
            raise ValueError(f'OmniBench TSV has {len(data)} rows, expected {self.EXPECTED_ROWS}')
        if not data['index'].is_unique:
            raise ValueError('OmniBench TSV has duplicate index values')
        for idx, choices in zip(data['index'], data['choices']):
            options = ob_utils.parse_choices(choices)
            if not options or len(options) > len(ob_utils.ALL_CHOICES):
                raise ValueError(f'OmniBench index {idx}: invalid choices {choices!r}')
        for col in ('audio_path', 'image_path'):
            for idx, rel in zip(data['index'], data[col]):
                if not _is_safe_rel(rel):
                    raise ValueError(f'OmniBench index {idx}: unsafe {col} {rel!r}')

    # ------------------------------------------------------------------ #
    # Prompting
    # ------------------------------------------------------------------ #
    def dump_image(self, line):
        path = self._resolve_audio_path(line['image_path'])
        if not osp.isfile(path):
            raise FileNotFoundError(f'OmniBench image not found: {path}')
        return [path]

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]

        img_paths = self.dump_image(line)
        audio_paths = self.dump_audio(line)
        options = ob_utils.parse_choices(line['choices'])
        options_str = '\n'.join(f'{ob_utils.ALL_CHOICES[i]}. {opt}' for i, opt in enumerate(options))
        prompt = ('Please answer the following question based on the given image and audio:\n'
                  f"{line['question']}\n"
                  'Please choose only one answer from the following options:\n'
                  f'{options_str}\n'
                  'Answer with the option letter (A, B, C, or D).')
        msgs = [dict(type='image', value=p) for p in img_paths]
        msgs.extend([dict(type='audio', value=p) for p in audio_paths])
        msgs.append(dict(type='text', value=prompt))
        return msgs

    # ------------------------------------------------------------------ #
    # Evaluation
    # ------------------------------------------------------------------ #
    def _meta_by_index(self):
        meta = self.data.copy()
        meta['index'] = [str(x) for x in meta['index']]
        if not meta['index'].is_unique:
            dups = meta.loc[meta['index'].duplicated(), 'index'].tolist()[:5]
            raise ValueError(f'Metadata contains duplicate indices for {self.dataset_name}: {dups}')
        return {str(row['index']): row for _, row in meta.iterrows()}

    def evaluate(self, eval_file, **judge_kwargs):
        data = _load_eval_frame(eval_file)
        for col in ('index', 'prediction'):
            if col not in data.columns:
                raise ValueError(f'OmniBench eval file missing column: {col}')

        data['index'] = data['index'].astype(str)
        if not data['index'].is_unique:
            raise ValueError('OmniBench eval file has duplicate indices')

        meta_by_idx = self._meta_by_index()
        unknown = [i for i in data['index'] if i not in meta_by_idx]
        if unknown:
            raise ValueError(f'OmniBench eval file has {len(unknown)} unknown indices, e.g. {unknown[:5]}')

        for col in ('choices', 'answer', 'audio_type', 'task_type'):
            if col not in data.columns:
                data[col] = [meta_by_idx[i][col] for i in data['index']]
            else:
                data[col] = [
                    meta_by_idx[i][col] if (pd.isna(v) or str(v) == '') else v
                    for i, v in zip(data['index'], data[col])
                ]

        extracted_col, hit_col, invalid_col = [], [], []
        for _, row in data.iterrows():
            pred = row['prediction']
            pred = '' if pd.isna(pred) else str(pred)
            gt = str(row['answer']).strip()
            extracted, hit, invalid = ob_utils.score_omnibench_prediction(pred, ob_utils.parse_choices(row['choices']),
                                                                          gt)
            extracted_col.append(extracted)
            hit_col.append(int(hit))
            invalid_col.append(int(invalid))

        data['extracted'] = extracted_col
        data['hit'] = hit_col
        data['invalid'] = invalid_col

        result_file = get_intermediate_file_path(eval_file, '_exact_matching_result')
        dump(data, result_file)

        def _summary_row(split, category, sub):
            count = len(sub)
            correct = int(sub['hit'].sum())
            acc = float(correct) / count if count else 0.0
            invalid_rate = float(sub['invalid'].sum()) / count if count else 0.0
            return [split, category, count, correct, acc, invalid_rate]

        rows = [_summary_row('Overall', 'Overall', data)]
        for split in ('audio_type', 'task_type'):
            for category in sorted(data[split].astype(str).unique()):
                rows.append(_summary_row(split, category, data[data[split].astype(str) == category]))

        summary = pd.DataFrame(rows, columns=['split', 'category', 'count', 'correct', 'acc', 'invalid_rate'])
        acc_file = get_intermediate_file_path(eval_file, '_acc', 'csv')
        dump(summary, acc_file)
        logger.info(f'{self.dataset_name} evaluation: Overall acc={float(summary.loc[0, "acc"]) * 100:.2f}% '
                    f'over {len(data)} samples (invalid_rate={float(summary.loc[0, "invalid_rate"]) * 100:.2f}%).')
        return summary
