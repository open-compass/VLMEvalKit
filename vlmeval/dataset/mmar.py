import hashlib
import json
import os
import os.path as osp
import shutil
import tarfile
from collections import Counter

import pandas as pd

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, get_logger, load, toliststr
from .audio_base import AudioBaseDataset, audio_read_ok
from .utils import mmar as mmar_utils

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


def _normalize_audio_relpath(raw_path):
    rel = mmar_utils.clean_inline_text(raw_path).replace('\\', '/')
    while rel.startswith('./'):
        rel = rel[2:]
    rel = rel.lstrip('/')
    parts = [p for p in rel.split('/') if p]
    if not parts or any(p == '..' for p in parts):
        raise ValueError(f'Unsafe audio_path in MMAR metadata: {raw_path!r}')
    return '/'.join(parts)


def _file_lock(lock_path):
    try:
        from filelock import FileLock
    except ImportError as err:
        raise ImportError('Please install filelock to download MMAR safely: pip install filelock') from err
    return FileLock(lock_path)


def _load_tsv_frame(tsv_path):
    return pd.read_csv(tsv_path, sep='\t', dtype=str, keep_default_na=False)


def _load_meta_jsonl(meta_path):
    """Parse upstream ``MMAR-meta.jsonl`` into cleaned TSV records.

    Only the evaluation/metadata columns are kept; upstream ``cue``, ``rubric`` and
    ``thinking`` annotations are intentionally dropped.
    """
    records = []
    seen_indices = set()
    with open(meta_path, 'r', encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                sample = json.loads(line)
            except json.JSONDecodeError as err:
                raise ValueError(f'Invalid JSON on line {line_no} of MMAR metadata {meta_path}') from err
            index = mmar_utils.clean_inline_text(sample.get('id')) or str(len(records))
            if index in seen_indices:
                raise ValueError(f'Duplicate sample id in MMAR metadata: {index!r}')
            seen_indices.add(index)
            audio_rel = _normalize_audio_relpath(sample.get('audio_path'))
            if toliststr(audio_rel) != [audio_rel]:
                raise ValueError(f'Unexpected toliststr shape for MMAR audio_path: {audio_rel!r}')
            choices = [mmar_utils.clean_inline_text(c) for c in (sample.get('choices') or [])]
            records.append({
                'index': index,
                'audio_path': audio_rel,
                'question': mmar_utils.clean_inline_text(sample.get('question')),
                'choices': json.dumps(choices, ensure_ascii=False),
                'answer': mmar_utils.clean_inline_text(sample.get('answer')),
                'modality': mmar_utils.clean_inline_text(sample.get('modality')),
                'category': mmar_utils.clean_inline_text(sample.get('category')),
                'sub-category': mmar_utils.clean_inline_text(sample.get('sub-category')),
                'language': mmar_utils.clean_inline_text(sample.get('language')),
                'source': mmar_utils.clean_inline_text(sample.get('source')),
                'url': mmar_utils.clean_inline_text(sample.get('url')),
                'timestamp': mmar_utils.clean_inline_text(sample.get('timestamp')),
            })
    if not records:
        raise ValueError(f'MMAR metadata is empty: {meta_path}')
    return records


def _safe_extract_tar(tar_path, target_dir):
    """Extract tar.gz safely with path-traversal and non-file member checks."""
    abs_target = osp.realpath(target_dir)
    os.makedirs(abs_target, exist_ok=True)
    with tarfile.open(tar_path, 'r:gz') as tf:
        members = tf.getmembers()
        safe_members = []
        for member in members:
            if not (member.isfile() or member.isdir()):
                raise ValueError(f'Refusing non-regular member in MMAR archive: {member.name!r}')
            norm_name = osp.normpath(member.name)
            if osp.isabs(norm_name) or norm_name == '..' or norm_name.startswith('../'):
                raise ValueError(f'Unsafe member path in MMAR archive: {member.name!r}')
            dest = osp.realpath(osp.join(abs_target, norm_name))
            if dest != abs_target and not dest.startswith(abs_target + osp.sep):
                raise ValueError(f'Member escapes extraction directory: {member.name!r}')
            safe_members.append(member)
        if hasattr(tarfile, 'data_filter'):
            tf.extractall(path=abs_target, members=safe_members, filter='data')
        else:
            tf.extractall(path=abs_target, members=safe_members)


def _sample_records_for_audio_check(records):
    if len(records) <= 25:
        return list(records)
    mid = len(records) // 2
    idxs = list(range(10)) + list(range(mid - 2, mid + 3)) + list(range(len(records) - 10, len(records)))
    seen = set()
    sampled = []
    for idx in idxs:
        if 0 <= idx < len(records) and idx not in seen:
            seen.add(idx)
            sampled.append(records[idx])
    return sampled


class MMARDataset(AudioBaseDataset):
    """MMAR: A Challenging Benchmark for Deep Reasoning in Speech, Audio, Music, and Their Mix.

    Paper: https://arxiv.org/abs/2505.13032 (NeurIPS 2025)
    Dataset: https://huggingface.co/datasets/BoJack/MMAR (License: CC-BY-NC-4.0)
    Metadata & official evaluator: https://github.com/ddlBoJack/MMAR @ ``a355584b33638e48462c817a7c001db1c54f6eb2``

    Notes:
    - ``TYPE = 'MCQ'`` follows ``MMSUDataset``, while scoring uses a logic-equivalent port
      of the official choice-text ``string_match`` evaluator rather than option-letter extraction.
    - ``ddlBoJack/MMAR`` does not ship an inference prompt script; ``build_prompt`` formats
      choices with ``- `` bullets and asks for verbatim choice text. Absolute scores are therefore
      not directly comparable to paper Table 2 when prompts or serving settings differ.
    - Metadata comes from the corrected upstream ``MMAR-meta.jsonl`` (GitHub ``ddlBoJack/MMAR``),
      while audio comes from ``mmar-audio.tar.gz`` on Hugging Face; both are SHA-256 pinned.
    """

    TYPE = 'MCQ'
    MODALITY = 'AUDIO'
    # Audio archive: Hugging Face dataset repo.
    HF_DATASET = 'BoJack/MMAR'
    HF_REVISION = '3bd051123480e80d273ae9e8e9f1653f49010ac7'
    AUDIO_TAR = 'mmar-audio.tar.gz'
    AUDIO_TAR_SHA256 = 'a84cea951de2e4ef9fbf23a003a7f6a4e319df7d62bf3a36c4f09efc56612c12'
    # Metadata: corrected upstream JSONL from the official GitHub repo.
    META_REVISION = 'a355584b33638e48462c817a7c001db1c54f6eb2'
    META_FILE = 'MMAR-meta.jsonl'
    META_URL = f'https://raw.githubusercontent.com/ddlBoJack/MMAR/{META_REVISION}/{META_FILE}'
    META_SHA256 = '1c9a343e7bebf1037482b935c54eacd43cc63df7b2c668724b5560caf1f84fad'
    MIN_EXTRACT_FREE_BYTES = 4 * 1024**3
    BREAKDOWN_FIELDS = ['modality', 'category', 'sub-category']

    @classmethod
    def supported_datasets(cls):
        return ['MMAR']

    def load_data(self, dataset):
        assert dataset == 'MMAR', dataset
        data_root = LMUDataRoot()
        tsv_path = osp.join(data_root, f'{dataset}.tsv')
        audio_dir = osp.join(data_root, 'audios', dataset)
        self.data_path = tsv_path
        if self._cached_tsv_is_current(tsv_path, audio_dir):
            logger.info(f'Loading MMAR from {tsv_path}')
            data = _load_tsv_frame(tsv_path)
            self._validate_loaded_frame(data)
            return data
        return self._download_and_convert(tsv_path)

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

        Must be called while holding the MMAR file lock, right after the TSV is in place.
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
            raise ValueError(f'MMAR metadata is missing required columns: {sorted(missing)}')
        if len(data) == 0:
            raise ValueError('MMAR metadata TSV is empty.')
        data['index'] = [str(x) for x in data['index']]
        if not data['index'].is_unique:
            dups = data.loc[data['index'].duplicated(), 'index'].tolist()[:5]
            raise ValueError(f'Duplicate indices found in MMAR metadata: {dups}')
        for choices_cell in data['choices']:
            mmar_utils.parse_choices(choices_cell)
        for p in data['audio_path']:
            rel = str(p).replace('\\', '/')
            if '..' in rel.split('/'):
                raise ValueError(f'Unsafe audio_path in MMAR TSV: {p!r}')

    def _download_and_convert(self, tsv_path):
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as err:
            raise ImportError('Please install huggingface_hub to download MMAR: pip install huggingface_hub') from err

        data_root = LMUDataRoot()
        audio_dir = osp.join(data_root, 'audios', 'MMAR')
        os.makedirs(audio_dir, exist_ok=True)
        os.makedirs(osp.dirname(tsv_path), exist_ok=True)
        lock_path = osp.join(audio_dir, '.mmar.lock')

        with _file_lock(lock_path):
            # Re-check under the lock: a concurrent process may have rebuilt the TSV in the meantime.
            if self._cached_tsv_is_current(tsv_path, audio_dir):
                logger.info(f'Loading MMAR from {tsv_path}')
                data = _load_tsv_frame(tsv_path)
                self._validate_loaded_frame(data)
                return data
            if osp.exists(tsv_path):
                logger.info(f'Rebuilding {tsv_path}: cached TSV is empty, unversioned, or does not match '
                            f'the pinned metadata revision {self.META_REVISION[:12]} '
                            f'(sha256={self.META_SHA256[:12]}).')

            meta_path = self._ensure_meta_downloaded(audio_dir)
            records = _load_meta_jsonl(meta_path)
            choice_len_counter = Counter(len(json.loads(rec['choices'])) for rec in records)
            missing_answer_count = sum(rec['answer'] not in json.loads(rec['choices']) for rec in records)
            if missing_answer_count:
                logger.warning(f'{missing_answer_count} / {len(records)} MMAR samples have answers not '
                               'matching any entry in choices; they are scored as-is.')

            # Keyed on AUDIO_TAR_SHA256 via the .extracted sentinel, so a metadata-only refresh reuses
            # the already extracted audio instead of re-downloading it.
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
            logger.info(f'Prepared MMAR metadata at {tsv_path} ({len(data)} samples, '
                        f'choice counts={dict(sorted(choice_len_counter.items()))})')
            return data

    def _ensure_meta_downloaded(self, audio_dir):
        """Return a SHA-256 verified local copy of the pinned upstream metadata JSONL.

        Must be called while holding the MMAR file lock.
        """
        meta_path = osp.join(audio_dir, self.META_FILE)
        if osp.isfile(meta_path) and _sha256_file(meta_path) == self.META_SHA256:
            logger.info(f'Reusing cached MMAR metadata {meta_path} (sha256={self.META_SHA256[:12]})')
            return meta_path

        from vlmeval.smp import download_file

        logger.info(f'Downloading MMAR metadata from {self.META_URL}...')
        tmp_meta = f'{meta_path}.{os.getpid()}.tmp'
        try:
            download_file(self.META_URL, tmp_meta)
            meta_sha = _sha256_file(tmp_meta)
            if meta_sha != self.META_SHA256:
                raise ValueError(f'MMAR metadata SHA-256 mismatch for {self.META_URL}: '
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
        sentinel_path = osp.join(audio_dir, '.extracted')
        expected_paths = [osp.join(audio_dir, rec['audio_path']) for rec in records]
        sample_paths = [osp.join(audio_dir, rec['audio_path']) for rec in _sample_records_for_audio_check(records)]
        if (osp.exists(sentinel_path) and all(osp.isfile(p) for p in expected_paths)
                and all(audio_read_ok(p) for p in sample_paths)):
            with open(sentinel_path, 'r', encoding='utf-8') as f:
                saved_sha = f.read().strip()
            if saved_sha == self.AUDIO_TAR_SHA256:
                logger.info(f'Reusing extracted MMAR audio in {audio_dir} (sha256={saved_sha[:12]})')
                return

        logger.info(f'Downloading MMAR audio archive from Hugging Face ({self.HF_DATASET}@{self.HF_REVISION[:8]})...')
        tar_path = hf_hub_download(
            repo_id=self.HF_DATASET,
            filename=self.AUDIO_TAR,
            repo_type='dataset',
            revision=self.HF_REVISION,
        )
        tar_sha = _sha256_file(tar_path)
        if tar_sha != self.AUDIO_TAR_SHA256:
            raise ValueError(f'MMAR audio archive SHA-256 mismatch for {self.HF_DATASET}@{self.HF_REVISION}: '
                             f'expected {self.AUDIO_TAR_SHA256}, got {tar_sha}.')

        free_bytes = shutil.disk_usage(audio_dir).free
        if free_bytes < self.MIN_EXTRACT_FREE_BYTES:
            raise OSError(f'Insufficient free disk space in {audio_dir} to extract MMAR audio: '
                          f'{free_bytes / (1024 ** 3):.2f} GiB available, '
                          f'need >= {self.MIN_EXTRACT_FREE_BYTES / (1024 ** 3):.1f} GiB.')

        logger.info(f'Extracting MMAR audio archive into {audio_dir}...')
        _safe_extract_tar(tar_path, audio_dir)

        missing_paths = [p for p in expected_paths if not osp.isfile(p)]
        if missing_paths:
            raise FileNotFoundError(f'MMAR audio extraction missing {len(missing_paths)} / {len(expected_paths)} '
                                    f'files (e.g. {missing_paths[0]}).')
        bad_paths = [p for p in sample_paths if not audio_read_ok(p)]
        if bad_paths:
            raise FileNotFoundError(f'MMAR audio extraction check failed for {len(bad_paths)} sampled files '
                                    f'(e.g. {bad_paths[0]}).')

        tmp_sentinel = f'{sentinel_path}.{os.getpid()}.tmp'
        with open(tmp_sentinel, 'w', encoding='utf-8') as f:
            f.write(tar_sha + '\n')
        os.replace(tmp_sentinel, sentinel_path)

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]

        audio_paths = self.dump_audio(line)
        choices = [mmar_utils.clean_inline_text(c) for c in mmar_utils.parse_choices(line['choices'])]
        question = mmar_utils.clean_inline_text(line['question'])
        # ddlBoJack/MMAR does not ship an inference prompt; "- " bullets avoid implying letter labels.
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
            choices = mmar_utils.parse_choices(meta_row['choices'])
            gold = mmar_utils.clean_inline_text(meta_row['answer'])
            pred = '' if pd.isna(row['prediction']) else str(row['prediction'])

            hits.append(int(mmar_utils.string_match(gold, pred, choices)))
            format_issues.append(mmar_utils.classify_format_issue(pred, choices))
            answers.append(gold)
            choices_col.append(json.dumps(choices, ensure_ascii=False))
            for field in self.BREAKDOWN_FIELDS:
                breakdown_cols[field].append(mmar_utils.clean_inline_text(meta_row.get(field, '')))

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
        logger.info(f'MMAR evaluation (official string_match @ {mmar_utils.UPSTREAM_EVAL_COMMIT[:8]}): '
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
            values = [mmar_utils.clean_inline_text(x) for x in data[field]]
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
