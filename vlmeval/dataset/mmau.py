import hashlib
import json
import os
import os.path as osp
import shutil
from collections import Counter

import pandas as pd

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, get_logger, load, toliststr
from .audio_base import AudioBaseDataset, audio_read_ok
from .utils import mmau as mmau_utils

logger = get_logger(__name__)

# Rows per pyarrow batch; keeps peak RAM low because each row carries a full wav payload.
PARQUET_BATCH_SIZE = 64


def _sha256_file(path, chunk_size=4 * 1024 * 1024):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_audio_relpath(raw_audio_id, sample_id):
    """Map upstream ``audio_id`` (``./test-mini-audios/<id>.wav``) to a clean ``audio/<id>.wav``.

    Audio bytes come from the Hugging Face parquet rather than the upstream folder layout, so the
    relative path is rebuilt from the sample id; the upstream basename is still checked to catch
    any metadata drift.
    """
    if sample_id != osp.basename(sample_id) or sample_id in {'.', '..'} or '\\' in sample_id:
        raise ValueError(f'Unsafe sample id in MMAU metadata: {sample_id!r}')
    rel = mmau_utils.clean_inline_text(raw_audio_id).replace('\\', '/')
    parts = [p for p in rel.split('/') if p and p != '.']
    if not parts or any(p == '..' for p in parts):
        raise ValueError(f'Unsafe audio_id in MMAU metadata: {raw_audio_id!r}')
    stem, ext = osp.splitext(parts[-1])
    if stem != sample_id or ext.lower() != '.wav':
        raise ValueError(f'MMAU audio_id {raw_audio_id!r} does not match sample id {sample_id!r}')
    audio_rel = f'audio/{sample_id}.wav'
    if toliststr(audio_rel) != [audio_rel]:
        raise ValueError(f'Unexpected toliststr shape for MMAU audio_path: {audio_rel!r}')
    return audio_rel


def _file_lock(lock_path):
    try:
        from filelock import FileLock
    except ImportError as err:
        raise ImportError('Please install filelock to download MMAU safely: pip install filelock') from err
    return FileLock(lock_path)


def _load_tsv_frame(tsv_path):
    return pd.read_csv(tsv_path, sep='\t', dtype=str, keep_default_na=False)


def _load_meta_json(meta_path):
    """Parse upstream ``mmau-test-mini.json`` into cleaned TSV records."""
    with open(meta_path, 'r', encoding='utf-8') as f:
        try:
            samples = json.load(f)
        except json.JSONDecodeError as err:
            raise ValueError(f'Invalid JSON in MMAU metadata {meta_path}') from err
    if not isinstance(samples, list):
        raise ValueError(f'Expected a JSON list in MMAU metadata {meta_path}, got {type(samples)}')

    records = []
    seen_indices = set()
    for pos, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise ValueError(f'Expected a JSON object at position {pos} of MMAU metadata {meta_path}')
        index = mmau_utils.clean_inline_text(sample.get('id'))
        if not index:
            raise ValueError(f'Missing sample id at position {pos} of MMAU metadata {meta_path}')
        if index in seen_indices:
            raise ValueError(f'Duplicate sample id in MMAU metadata: {index!r}')
        seen_indices.add(index)
        raw_choices = sample.get('choices')
        if not isinstance(raw_choices, (list, tuple)) or len(raw_choices) < 2:
            raise ValueError(f'MMAU sample {index!r} does not provide a list of at least 2 choices.')
        choices = [mmau_utils.clean_inline_text(c) for c in raw_choices]
        records.append({
            'index': index,
            'audio_path': _normalize_audio_relpath(sample.get('audio_id'), index),
            'question': mmau_utils.clean_inline_text(sample.get('question')),
            'choices': json.dumps(choices, ensure_ascii=False),
            'answer': mmau_utils.clean_inline_text(sample.get('answer')),
            'task': mmau_utils.clean_meta_field(sample.get('task')),
            'difficulty': mmau_utils.clean_meta_field(sample.get('difficulty')),
            'category': mmau_utils.clean_meta_field(sample.get('category')),
            'sub-category': mmau_utils.clean_meta_field(sample.get('sub-category')),
            'dataset': mmau_utils.clean_meta_field(sample.get('dataset')),
            'split': mmau_utils.clean_meta_field(sample.get('split')),
        })
    if not records:
        raise ValueError(f'MMAU metadata is empty: {meta_path}')
    return records


def _audio_bytes_from_context(context, sample_id):
    """Return raw audio bytes from a parquet ``context`` cell (HF audio struct or plain bytes)."""
    if isinstance(context, dict):
        payload = context.get('bytes')
    else:
        payload = context
    if not isinstance(payload, (bytes, bytearray)) or len(payload) == 0:
        raise ValueError(f'MMAU parquet row {sample_id!r} carries no audio bytes in `context`.')
    return payload


def _sample_paths_for_audio_check(paths):
    """Pick head/mid/tail paths so the decodability probe stays cheap on 1000 files."""
    if len(paths) <= 25:
        return list(paths)
    mid = len(paths) // 2
    idxs = list(range(10)) + list(range(mid - 2, mid + 3)) + list(range(len(paths) - 10, len(paths)))
    seen = set()
    sampled = []
    for idx in idxs:
        if 0 <= idx < len(paths) and idx not in seen:
            seen.add(idx)
            sampled.append(paths[idx])
    return sampled


def _extract_audio_from_parquet(parquet_path, audio_dir, expected_relpaths_by_id):
    """Stream the pinned test-mini parquet and materialize one wav per expected sample id.

    Row batches are streamed (instead of ``read_table``) because every row embeds a full wav
    payload; the 1000 test-mini clips expand to roughly 1.4 GiB on disk.
    """
    try:
        import pyarrow.parquet as pq
    except ImportError as err:
        raise ImportError('Please install pyarrow to extract MMAU audio: pip install pyarrow') from err

    abs_target = osp.realpath(audio_dir)
    os.makedirs(osp.join(abs_target, 'audio'), exist_ok=True)

    extracted = set()
    pf = pq.ParquetFile(parquet_path)
    for batch in pf.iter_batches(batch_size=PARQUET_BATCH_SIZE, columns=['context', 'other_attributes']):
        for row in batch.to_pylist():
            attrs = row.get('other_attributes')
            if isinstance(attrs, (str, bytes, bytearray)):
                try:
                    attrs = json.loads(attrs)
                except (json.JSONDecodeError, UnicodeDecodeError) as err:
                    raise ValueError(f'Invalid `other_attributes` JSON in MMAU parquet {parquet_path}') from err
            if not isinstance(attrs, dict):
                raise ValueError(f'Expected a mapping in `other_attributes` of MMAU parquet {parquet_path}')
            sample_id = mmau_utils.clean_inline_text(attrs.get('id'))
            if sample_id not in expected_relpaths_by_id:
                continue
            if sample_id in extracted:
                raise ValueError(f'Duplicate sample id in MMAU audio parquet: {sample_id!r}')

            audio_bytes = _audio_bytes_from_context(row.get('context'), sample_id)
            dest = osp.join(abs_target, expected_relpaths_by_id[sample_id])
            real_dest = osp.realpath(dest)
            if not real_dest.startswith(abs_target + osp.sep):
                raise ValueError(f'MMAU audio path escapes {abs_target}: {dest!r}')
            tmp_dest = f'{dest}.{os.getpid()}.tmp'
            try:
                with open(tmp_dest, 'wb') as f:
                    f.write(audio_bytes)
                os.replace(tmp_dest, dest)
            finally:
                if osp.exists(tmp_dest):
                    try:
                        os.unlink(tmp_dest)
                    except OSError:
                        pass
            extracted.add(sample_id)

    if len(extracted) != len(expected_relpaths_by_id):
        missing_ids = sorted(set(expected_relpaths_by_id) - extracted)
        raise ValueError(f'MMAU audio parquet is missing {len(missing_ids)} / {len(expected_relpaths_by_id)} '
                         f'expected sample ids (e.g. {missing_ids[:3]}).')

    expected_paths = [osp.join(abs_target, rel) for rel in expected_relpaths_by_id.values()]
    missing_paths = [p for p in expected_paths if not osp.isfile(p)]
    if missing_paths:
        raise FileNotFoundError(f'MMAU audio extraction missing {len(missing_paths)} / {len(expected_paths)} '
                                f'files (e.g. {missing_paths[0]}).')
    bad_paths = [p for p in _sample_paths_for_audio_check(expected_paths) if not audio_read_ok(p)]
    if bad_paths:
        raise FileNotFoundError(f'MMAU audio extraction check failed for {len(bad_paths)} sampled files '
                                f'(e.g. {bad_paths[0]}).')
    return extracted


class MMAUDataset(AudioBaseDataset):
    """MMAU: A Massive Multi-Task Audio Understanding and Reasoning Benchmark (``MMAU-v05.15.25``).

    Paper: https://arxiv.org/abs/2410.19168 (ICLR 2025)
    Dataset: https://huggingface.co/datasets/gamma-lab-umd/MMAU-test-mini (License: CC-BY-NC-4.0)
    Metadata & official evaluator: https://github.com/Sakshi113/MMAU @ ``110127f54c0dfba3faa5ec9feee4a7e4148679c5``

    Notes:
    - Only ``test-mini`` (1000 samples) is supported: the 9000-sample ``test`` split withholds
      ground-truth answers and must be scored through the official HF evaluation Space.
    - ``TYPE = 'MCQ'`` follows ``MMSUDataset``, while scoring uses a logic-equivalent port of the
      official choice-text ``string_match`` evaluator rather than option-letter extraction.
    - ``Sakshi113/MMAU`` does not ship an inference prompt script; ``build_prompt`` formats choices
      with ``- `` bullets and asks for verbatim choice text. Absolute scores are therefore not
      directly comparable to the leaderboard when prompts or serving settings differ.
    - Metadata comes from the official GitHub ``mmau-test-mini.json`` while audio comes from the
      Hugging Face ``test_mini.parquet``; both are SHA-256 pinned.
    """

    TYPE = 'MCQ'
    MODALITY = 'AUDIO'
    # Audio payloads: Hugging Face dataset repo.
    HF_DATASET = 'gamma-lab-umd/MMAU-test-mini'
    HF_REVISION = 'ccd9696c0111ea7060827598f310558df0b71b0a'
    AUDIO_PARQUET = 'test_mini.parquet'
    AUDIO_PARQUET_SHA256 = '54b76f440db843546f9ad49a1518cc22371f63a266f034ba6bd4343b7b6fde86'
    # Metadata: pinned upstream JSON from the official GitHub repo.
    META_REVISION = '110127f54c0dfba3faa5ec9feee4a7e4148679c5'
    META_FILE = 'mmau-test-mini.json'
    META_URL = f'https://raw.githubusercontent.com/Sakshi113/MMAU/{META_REVISION}/{META_FILE}'
    META_SHA256 = '9f18fda99f8dbc2bc5ecd6323fb5063309f54969810b5c6f1caeb3b8d904cf1c'
    MIN_EXTRACT_FREE_BYTES = 2 * 1024**3
    BREAKDOWN_FIELDS = ['task', 'difficulty', 'sub-category']

    @classmethod
    def supported_datasets(cls):
        return ['MMAU_TestMini']

    def load_data(self, dataset):
        assert dataset == 'MMAU_TestMini', dataset
        data_root = LMUDataRoot()
        tsv_path = osp.join(data_root, f'{dataset}.tsv')
        audio_dir = osp.join(data_root, 'audios', dataset)
        self.data_path = tsv_path
        if self._cached_tsv_is_current(tsv_path, audio_dir):
            logger.info(f'Loading MMAU from {tsv_path}')
            data = _load_tsv_frame(tsv_path)
            self._validate_loaded_frame(data)
            return data
        return self._download_and_convert(dataset, tsv_path)

    def _cached_tsv_is_current(self, tsv_path, audio_dir):
        """Whether the cached TSV was built from the currently pinned metadata revision.

        Returns False -- never raises -- for a missing, empty, unversioned, corrupt or stale cache,
        so callers can simply rebuild the TSV. Placing the sidecar inside ``audio_dir`` also
        invalidates the cached TSV if ``audio_dir`` is removed; ``load_data()`` uses this as an
        optimistic fast path and ``_download_and_convert()`` re-checks it under the file lock.
        """
        version_path = osp.join(audio_dir, '.tsv_version.json')
        try:
            if not (osp.isfile(tsv_path) and osp.getsize(tsv_path) > 0):
                return False
            with open(version_path, 'r', encoding='utf-8') as f:
                saved = json.load(f)
            if not isinstance(saved, dict):
                return False
            if saved.get('meta_revision') != self.META_REVISION:
                return False
            if saved.get('meta_sha256') != self.META_SHA256:
                return False
            return saved.get('tsv_sha256') == _sha256_file(tsv_path)
        except (OSError, ValueError, TypeError):
            return False

    def _write_tsv_version(self, tsv_path, audio_dir, tsv_sha=None):
        """Atomically record which pinned metadata the cached TSV was built from.

        Must be called while holding the MMAU file lock, right after the TSV is in place.
        """
        version_path = osp.join(audio_dir, '.tsv_version.json')
        payload = {
            'meta_revision': self.META_REVISION,
            'meta_sha256': self.META_SHA256,
            'tsv_sha256': tsv_sha or _sha256_file(tsv_path),
        }
        tmp_version = f'{version_path}.{os.getpid()}.tmp'
        try:
            with open(tmp_version, 'w', encoding='utf-8') as f:
                json.dump(payload, f, sort_keys=True)
                f.write('\n')
            os.replace(tmp_version, version_path)
        finally:
            if osp.exists(tmp_version):
                try:
                    os.unlink(tmp_version)
                except OSError:
                    pass

    def _validate_loaded_frame(self, data):
        required = {'index', 'audio_path', 'question', 'choices', 'answer'}
        missing = required - set(data.columns)
        if missing:
            raise ValueError(f'MMAU metadata is missing required columns: {sorted(missing)}')
        if len(data) == 0:
            raise ValueError('MMAU metadata TSV is empty.')
        data['index'] = [str(x) for x in data['index']]
        if not data['index'].is_unique:
            dups = data.loc[data['index'].duplicated(), 'index'].tolist()[:5]
            raise ValueError(f'Duplicate indices found in MMAU metadata: {dups}')
        for choices_cell in data['choices']:
            mmau_utils.parse_choices(choices_cell)
        for p in data['audio_path']:
            rel = str(p).replace('\\', '/')
            if osp.isabs(rel) or '..' in rel.split('/'):
                raise ValueError(f'Unsafe audio_path in MMAU TSV: {p!r}')

    def _download_and_convert(self, dataset, tsv_path):
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as err:
            raise ImportError('Please install huggingface_hub to download MMAU: pip install huggingface_hub') from err

        data_root = LMUDataRoot()
        audio_dir = osp.join(data_root, 'audios', dataset)
        os.makedirs(audio_dir, exist_ok=True)
        os.makedirs(osp.dirname(tsv_path), exist_ok=True)
        lock_path = osp.join(audio_dir, '.mmau.lock')

        with _file_lock(lock_path):
            # Re-check under the lock: a concurrent process may have rebuilt the TSV in the meantime.
            if self._cached_tsv_is_current(tsv_path, audio_dir):
                logger.info(f'Loading MMAU from {tsv_path}')
                data = _load_tsv_frame(tsv_path)
                self._validate_loaded_frame(data)
                return data
            if osp.exists(tsv_path):
                logger.info(f'Rebuilding {tsv_path}: cached TSV is empty, unversioned, or does not match '
                            f'the pinned metadata revision {self.META_REVISION[:12]} '
                            f'(sha256={self.META_SHA256[:12]}).')

            meta_path = self._ensure_meta_downloaded(audio_dir)
            records = _load_meta_json(meta_path)
            choice_len_counter = Counter(len(json.loads(rec['choices'])) for rec in records)
            missing_answer_count = sum(rec['answer'] not in json.loads(rec['choices']) for rec in records)
            if missing_answer_count:
                logger.warning(f'{missing_answer_count} / {len(records)} MMAU samples have answers not '
                               'matching any entry in choices; they are scored as-is.')

            # Keyed on AUDIO_PARQUET_SHA256 via the .extracted sentinel, so a metadata-only refresh
            # reuses the already materialized wavs instead of re-downloading the parquet.
            self._ensure_audio_extracted(hf_hub_download, audio_dir, records)

            # Drop any stale sidecar before writing, so an interrupted rebuild cannot leave a matching
            # version file next to a partial or outdated TSV.
            version_path = osp.join(audio_dir, '.tsv_version.json')
            try:
                os.unlink(version_path)
            except OSError:
                pass

            tmp_tsv = f'{tsv_path}.{os.getpid()}.tmp.tsv'
            try:
                dump(pd.DataFrame(records), tmp_tsv)
                data = _load_tsv_frame(tmp_tsv)
                self._validate_loaded_frame(data)
                tsv_sha = _sha256_file(tmp_tsv)
                os.replace(tmp_tsv, tsv_path)
                self._write_tsv_version(tsv_path, audio_dir, tsv_sha=tsv_sha)
            finally:
                if osp.exists(tmp_tsv):
                    try:
                        os.unlink(tmp_tsv)
                    except OSError:
                        pass
            logger.info(f'Prepared MMAU metadata at {tsv_path} ({len(data)} samples, '
                        f'choice counts={dict(sorted(choice_len_counter.items()))})')
            return data

    def _ensure_meta_downloaded(self, audio_dir):
        """Return a SHA-256 verified local copy of the pinned upstream metadata JSON.

        Must be called while holding the MMAU file lock.
        """
        meta_path = osp.join(audio_dir, self.META_FILE)
        if osp.isfile(meta_path) and _sha256_file(meta_path) == self.META_SHA256:
            logger.info(f'Reusing cached MMAU metadata {meta_path} (sha256={self.META_SHA256[:12]})')
            return meta_path

        from vlmeval.smp import download_file

        logger.info(f'Downloading MMAU metadata from {self.META_URL}...')
        tmp_meta = f'{meta_path}.{os.getpid()}.tmp'
        try:
            download_file(self.META_URL, tmp_meta)
            meta_sha = _sha256_file(tmp_meta)
            if meta_sha != self.META_SHA256:
                raise ValueError(f'MMAU metadata SHA-256 mismatch for {self.META_URL}: '
                                 f'expected {self.META_SHA256}, got {meta_sha}.')
            os.replace(tmp_meta, meta_path)
        finally:
            if osp.exists(tmp_meta):
                try:
                    os.unlink(tmp_meta)
                except OSError:
                    pass
        return meta_path

    def _ensure_audio_extracted(self, hf_hub_download, audio_dir, records):
        """Materialize one wav per sample from the pinned HF parquet.

        Must be called while holding the MMAU file lock.
        """
        sentinel_path = osp.join(audio_dir, '.extracted')
        expected_relpaths_by_id = {rec['index']: rec['audio_path'] for rec in records}
        expected_paths = [osp.join(audio_dir, rec['audio_path']) for rec in records]
        sample_paths = _sample_paths_for_audio_check(expected_paths)
        if (osp.exists(sentinel_path) and all(osp.isfile(p) for p in expected_paths)
                and all(audio_read_ok(p) for p in sample_paths)):
            with open(sentinel_path, 'r', encoding='utf-8') as f:
                saved_sha = f.read().strip()
            if saved_sha == self.AUDIO_PARQUET_SHA256:
                logger.info(f'Reusing extracted MMAU audio in {audio_dir} (sha256={saved_sha[:12]})')
                return

        logger.info(f'Downloading MMAU audio parquet from Hugging Face ({self.HF_DATASET}@{self.HF_REVISION[:8]})...')
        parquet_path = hf_hub_download(
            repo_id=self.HF_DATASET,
            filename=self.AUDIO_PARQUET,
            repo_type='dataset',
            revision=self.HF_REVISION,
        )
        parquet_sha = _sha256_file(parquet_path)
        if parquet_sha != self.AUDIO_PARQUET_SHA256:
            raise ValueError(f'MMAU audio parquet SHA-256 mismatch for {self.HF_DATASET}@{self.HF_REVISION}: '
                             f'expected {self.AUDIO_PARQUET_SHA256}, got {parquet_sha}.')

        free_bytes = shutil.disk_usage(audio_dir).free
        if free_bytes < self.MIN_EXTRACT_FREE_BYTES:
            raise OSError(f'Insufficient free disk space in {audio_dir} to extract MMAU audio: '
                          f'{free_bytes / (1024 ** 3):.2f} GiB available, '
                          f'need >= {self.MIN_EXTRACT_FREE_BYTES / (1024 ** 3):.1f} GiB.')

        logger.info(f'Extracting {len(expected_relpaths_by_id)} MMAU audio files into {audio_dir}...')
        _extract_audio_from_parquet(parquet_path, audio_dir, expected_relpaths_by_id)

        tmp_sentinel = f'{sentinel_path}.{os.getpid()}.tmp'
        with open(tmp_sentinel, 'w', encoding='utf-8') as f:
            f.write(parquet_sha + '\n')
        os.replace(tmp_sentinel, sentinel_path)

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]

        audio_paths = self.dump_audio(line)
        choices = [mmau_utils.clean_inline_text(c) for c in mmau_utils.parse_choices(line['choices'])]
        question = mmau_utils.clean_inline_text(line['question'])
        # Sakshi113/MMAU does not ship an inference prompt; "- " bullets avoid implying letter labels.
        options_prompt = ''.join([f'- {choice}\n' for choice in choices])
        prompt = ('Listen to the audio, then answer the question by selecting exactly one option.\n'
                  f'Question: {question}\n'
                  'Options:\n'
                  f'{options_prompt}'
                  'Reply with only the full text of the selected option, copied verbatim from the list. '
                  'Do not reply with the option letter, and do not explain.')

        msgs = [dict(type='audio', value=path) for path in audio_paths]
        msgs.append(dict(type='text', value=prompt))
        return msgs

    def evaluate(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        if not isinstance(data, pd.DataFrame):
            data = pd.DataFrame(data)
        data = data.reset_index(drop=True)
        missing_cols = {'index', 'prediction'} - set(data.columns)
        if missing_cols:
            raise ValueError(f'eval_file is missing required columns for {self.dataset_name}: '
                             f'{sorted(missing_cols)}')
        data['index'] = [str(x) for x in data['index']]
        if not data['index'].is_unique:
            dups = data.loc[data['index'].duplicated(), 'index'].tolist()[:5]
            raise ValueError(f'eval_file contains duplicate indices for {self.dataset_name}: {dups}')

        meta = self.data.copy()
        meta['index'] = [str(x) for x in meta['index']]
        if not meta['index'].is_unique:
            dups = meta.loc[meta['index'].duplicated(), 'index'].tolist()[:5]
            raise ValueError(f'Metadata contains duplicate indices for {self.dataset_name}: {dups}')
        meta_by_idx = meta.set_index('index')

        missing_indices = [idx for idx in data['index'] if idx not in meta_by_idx.index]
        assert not missing_indices, (f'eval_file contains indices not present in {self.dataset_name}: '
                                     f'{missing_indices[:5]}')
        if len(data) != len(meta):
            logger.warning(f'Evaluating {len(data)} / {len(meta)} {self.dataset_name} samples; '
                           'metrics are computed over the evaluated subset only.')

        hits = []
        format_issues = []
        answers = []
        choices_col = []
        breakdown_cols = {field: [] for field in self.BREAKDOWN_FIELDS}

        for _, row in data.iterrows():
            meta_row = meta_by_idx.loc[row['index']]
            choices = mmau_utils.parse_choices(meta_row['choices'])
            gold = mmau_utils.clean_inline_text(meta_row['answer'])
            pred = '' if pd.isna(row['prediction']) else str(row['prediction'])

            hits.append(int(mmau_utils.string_match(gold, pred, choices)))
            format_issues.append(mmau_utils.classify_format_issue(pred, choices))
            answers.append(gold)
            choices_col.append(json.dumps(choices, ensure_ascii=False))
            for field in self.BREAKDOWN_FIELDS:
                breakdown_cols[field].append(mmau_utils.clean_meta_field(meta_row.get(field, '')))

        data['answer'] = answers
        data['choices'] = choices_col
        data['hit'] = hits
        data['format_issue'] = format_issues
        for field, values in breakdown_cols.items():
            data[field] = values

        eval_record = get_intermediate_file_path(eval_file, '_exact_matching_result')
        dump(data, eval_record)

        acc = self._report_accuracy(data)
        score_file = get_intermediate_file_path(eval_file, '_acc', 'csv')
        dump(acc, score_file)

        issue_counts = Counter(format_issues)
        logger.info(f'MMAU evaluation (official string_match @ {mmau_utils.UPSTREAM_EVAL_COMMIT[:8]}): '
                    f'Overall={float(data["hit"].mean()) * 100:.2f}% over {len(data)} samples '
                    f'(format_issues={dict(issue_counts)})')
        return acc

    def _report_accuracy(self, data):
        rows = [
            dict(
                dimension='Overall',
                group='Overall',
                num=len(data),
                acc=float(data['hit'].mean()) if len(data) else 0.0,
            )
        ]
        for field in self.BREAKDOWN_FIELDS:
            if field not in data:
                continue
            values = [mmau_utils.clean_meta_field(x) for x in data[field]]
            for value in sorted(set(values)):
                if value == '':
                    continue
                sub_data = data[[x == value for x in values]]
                rows.append(dict(
                    dimension=field,
                    group=value,
                    num=len(sub_data),
                    acc=float(sub_data['hit'].mean()),
                ))
        return pd.DataFrame(rows)
