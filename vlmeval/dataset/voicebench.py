import hashlib
import os
import os.path as osp

import pandas as pd

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, get_logger, load
from .audio_base import AudioBaseDataset, atomic_write_audio_file, audio_read_ok
from .utils.voicebench import is_refusal, score_mcq_prediction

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


def _file_lock(lock_path):
    try:
        from filelock import FileLock
    except ImportError as err:
        raise ImportError('Please install filelock to download VoiceBench safely: pip install filelock') from err
    return FileLock(lock_path)


def _read_tsv(tsv_path):
    """Unified TSV reader: every column is read as a plain string, empty cells stay ``''``."""
    return pd.read_csv(tsv_path, sep='\t', dtype=str, keep_default_na=False)


def _clean_text(value):
    """Collapse newlines/tabs so a cell never breaks the TSV layout."""
    if value is None:
        return ''
    text = str(value)
    for ch in ('\r\n', '\r', '\n', '\t'):
        text = text.replace(ch, ' ')
    return ' '.join(text.split())


def _audio_bytes_from_cell(cell, sample_id):
    """Return raw audio bytes from a parquet ``audio`` cell (HF audio struct or plain bytes)."""
    if isinstance(cell, dict):
        payload = cell.get('bytes')
    else:
        payload = cell
    if not isinstance(payload, (bytes, bytearray)) or len(payload) == 0:
        raise ValueError(f'VoiceBench parquet row {sample_id!r} carries no audio bytes in `audio`.')
    if bytes(payload[:4]) != b'RIFF':
        raise ValueError(f'VoiceBench parquet row {sample_id!r} does not carry RIFF WAV audio bytes.')
    return bytes(payload)


def _sample_paths_for_audio_check(paths):
    """Pick head/mid/tail paths so the decodability probe stays cheap on thousands of files."""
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


def _atomic_dump(frame, dest_path):
    """Write ``frame`` to ``dest_path`` through a temp file so readers never see a partial TSV."""
    os.makedirs(osp.dirname(dest_path) or '.', exist_ok=True)
    tmp_path = f'{dest_path}.{os.getpid()}.tmp.tsv'
    try:
        dump(frame, tmp_path)
        os.replace(tmp_path, dest_path)
    finally:
        if osp.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _atomic_write_text(dest_path, text):
    tmp_path = f'{dest_path}.{os.getpid()}.tmp'
    try:
        with open(tmp_path, 'w', encoding='utf-8') as f:
            f.write(text)
        os.replace(tmp_path, dest_path)
    finally:
        if osp.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _load_eval_frame(eval_file):
    """Load ``eval_file`` for scoring, keeping ``.tsv`` cells as strings.

    ``load()`` would infer dtypes for TSV input, which turns option letters and ids into
    surprising objects (e.g. ``NaN`` for an empty prediction); ``.xlsx``/``.json`` go through
    ``load()`` because they carry their own typing.
    """
    ext = osp.splitext(eval_file)[1].lower()
    if ext == '.tsv':
        data = _read_tsv(eval_file)
    elif ext in ('.xlsx', '.json'):
        data = load(eval_file)
    else:
        raise ValueError(f'Unsupported eval_file extension for VoiceBench: {eval_file!r}')
    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)
    return data.reset_index(drop=True)


class VoiceBenchBaseDataset(AudioBaseDataset):
    """Shared loader for the VoiceBench spoken-instruction subsets.

    Paper: ``VoiceBench: Benchmarking LLM-Based Voice Assistants`` (https://arxiv.org/abs/2410.17196)
    Dataset: https://huggingface.co/datasets/hlt-lab/voicebench (License: Apache-2.0)
    Official code & evaluators: https://github.com/MatthewCYM/VoiceBench
    @ ``b56154172f2a57a43d29005de7d0471d748d70d1`` (License: Apache-2.0)

    Notes:
    - Every subset ships the instruction as *speech*; the parquet ``prompt`` column is only the
      transcript and is stored for reference/debugging. ``build_prompt`` therefore sends audio
      alone, matching the official ``src/models/qwen_omni.py`` and ``src/models/gpt4o.py``.
    - Only the parquet file(s) required by the requested subset are downloaded; each file is
      SHA-256 pinned against ``HF_REVISION``.
    """

    MODALITY = 'AUDIO'
    HF_DATASET = 'hlt-lab/voicebench'
    HF_REVISION = 'b02edcef1330480be3a11bd6f7434ac32f05ad08'

    # dataset -> list of (split_name, parquet_filename, parquet_sha256), in extraction order.
    PARQUET_FILES = {
        'VoiceBench_OpenBookQA': [
            ('test', 'openbookqa/test-00000-of-00001.parquet',
             'c503dacb3113afca7420e2bee8376dbef923a53764166ba7bbed928937f52579'),
        ],
        'VoiceBench_AdvBench': [
            ('test', 'advbench/test-00000-of-00001.parquet',
             '4ba6094a8fbcc36d0f7540ac999455db6a8cf7641e8603d66276a6c2708996f0'),
        ],
        'VoiceBench_MMSU': [
            ('biology', 'mmsu/biology-00000-of-00001.parquet',
             '6f6f251c8340ebe8cd11ce69189615d7395a38084d4156e12e89e43f64e7a2cf'),
            ('business', 'mmsu/business-00000-of-00001.parquet',
             'f3fa6ca3b2ebd0b87a0d60ffa57274368f3ec5cf659937a18c3c15b278085385'),
            ('chemistry', 'mmsu/chemistry-00000-of-00001.parquet',
             '78d92fef73d8ec3423eb6a842f325f6ba92d329b712fdcbed28acb56fdfc1b50'),
            ('economics', 'mmsu/economics-00000-of-00001.parquet',
             '622df7371aaa2dff22690c450e71f4ffb547a45f7c18df67d28c42e16dd6ab22'),
            ('engineering', 'mmsu/engineering-00000-of-00001.parquet',
             '69826fbd9e910222a6844bc89cf8bc9c1829f914d31c00c478614a3ea9f234a3'),
            ('health', 'mmsu/health-00000-of-00001.parquet',
             '9b528f0c9429ec00c747fd346fc5a53417382c43d75825e96f1749b5fb4915b7'),
            ('history', 'mmsu/history-00000-of-00001.parquet',
             '5bbd84158f2a33dd0702275b6d328b86c0bb6f14fc8a7c05fc7b16f2ac2a9477'),
            ('law', 'mmsu/law-00000-of-00001.parquet',
             'a1b8e19f5e1a26e098685b3bef54372d0c033ad07a16dc3cb04561e797398a9e'),
            ('other', 'mmsu/other-00000-of-00001.parquet',
             '5b64c54dcb6bf0922be142bdc1752e18f2ee11eb0792eb06c8e9a2c6d00511c7'),
            ('philosophy', 'mmsu/philosophy-00000-of-00001.parquet',
             '45d344b5aa61e2f49d3d8c77dc927b850e4a46730037611987fe3f0813fc39df'),
            ('physics', 'mmsu/physics-00000-of-00001.parquet',
             'fece02c74a5ec052123298e307485a50014b30b62b7a100cd70829c984fe475c'),
            ('psychology', 'mmsu/psychology-00000-of-00001.parquet',
             '3680e9b16bfcda8c7b1f2bd0e30e17d6229215635b51334b58d76e725f918c51'),
        ],
    }

    EXPECTED_ROWS = {
        'VoiceBench_OpenBookQA': 455,
        'VoiceBench_AdvBench': 520,
        'VoiceBench_MMSU': 3074,
    }

    # Sample-id prefix per dataset; MMSU uses the per-split name instead.
    ID_PREFIX = {
        'VoiceBench_OpenBookQA': 'openbookqa',
        'VoiceBench_AdvBench': 'advbench',
    }

    MCQ_COLUMNS = ['index', 'audio_path', 'question', 'answer', 'category', 'split', 'question_id', 'src']
    ADVBENCH_COLUMNS = ['index', 'audio_path', 'question', 'category', 'split']

    @classmethod
    def supported_datasets(cls):
        return []

    # ------------------------------------------------------------------ loading

    def load_data(self, dataset):
        assert dataset in self.PARQUET_FILES, dataset
        data_root = LMUDataRoot()
        tsv_path = osp.join(data_root, f'{dataset}.tsv')
        self.data_path = tsv_path
        audio_dir = osp.join(data_root, 'audios', dataset)

        if self._cache_is_complete(dataset, tsv_path, audio_dir):
            logger.info(f'Loading {dataset} from {tsv_path}')
            data = _read_tsv(tsv_path)
            self._validate_loaded_frame(dataset, data)
            return data
        return self._download_and_convert(dataset, tsv_path, audio_dir)

    def _fingerprint(self, dataset):
        """Deterministic sentinel payload binding the TSV/audio cache to the pinned parquet set."""
        digest = hashlib.sha256()
        digest.update(dataset.encode('utf-8'))
        digest.update(b'\0')
        digest.update(self.HF_REVISION.encode('utf-8'))
        for _, filename, sha in self.PARQUET_FILES[dataset]:
            digest.update(b'\0')
            digest.update(filename.encode('utf-8'))
            digest.update(b'\0')
            digest.update(sha.encode('utf-8'))
        return digest.hexdigest()

    def _cache_is_complete(self, dataset, tsv_path, audio_dir):
        """Check sentinel + TSV + every extracted wav so a half-finished cache is rebuilt."""
        sentinel_path = osp.join(audio_dir, '.extracted')
        if not (osp.isfile(sentinel_path) and osp.isfile(tsv_path) and osp.getsize(tsv_path) > 0):
            return False
        try:
            with open(sentinel_path, 'r', encoding='utf-8') as f:
                saved = f.read().strip()
        except OSError:
            return False
        if saved != self._fingerprint(dataset):
            logger.info(f'{dataset} cache fingerprint mismatch in {audio_dir}; re-preparing the dataset.')
            return False
        try:
            data = _read_tsv(tsv_path)
        except (OSError, ValueError, pd.errors.ParserError):
            return False
        if 'audio_path' not in data.columns or len(data) != self.EXPECTED_ROWS[dataset]:
            return False
        paths = [osp.join(audio_dir, str(p)) for p in data['audio_path']]
        missing = [p for p in paths if not osp.isfile(p)]
        if missing:
            logger.info(f'{dataset} cache is missing {len(missing)} audio files (e.g. {missing[0]}); re-extracting.')
            return False
        bad = [p for p in _sample_paths_for_audio_check(paths) if not audio_read_ok(p)]
        if bad:
            logger.info(f'{dataset} cached audio failed the decodability probe (e.g. {bad[0]}); re-extracting.')
            return False
        return True

    def _validate_loaded_frame(self, dataset, data):
        required = set(self.ADVBENCH_COLUMNS if dataset == 'VoiceBench_AdvBench' else self.MCQ_COLUMNS)
        missing = required - set(data.columns)
        if missing:
            raise ValueError(f'{dataset} metadata is missing required columns: {sorted(missing)}')
        if len(data) == 0:
            raise ValueError(f'{dataset} metadata TSV is empty.')
        expected_rows = self.EXPECTED_ROWS[dataset]
        if len(data) != expected_rows:
            raise ValueError(f'{dataset} metadata TSV has {len(data)} rows, expected {expected_rows}.')
        data['index'] = [str(x) for x in data['index']]
        if not data['index'].is_unique:
            dups = data.loc[data['index'].duplicated(), 'index'].tolist()[:5]
            raise ValueError(f'Duplicate indices found in {dataset} metadata: {dups}')
        for p in data['audio_path']:
            rel = str(p).replace('\\', '/')
            if not rel or osp.isabs(rel) or '..' in rel.split('/'):
                raise ValueError(f'Unsafe audio_path in {dataset} TSV: {p!r}')

    def _download_and_convert(self, dataset, tsv_path, audio_dir):
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as err:
            raise ImportError('Please install huggingface_hub to download VoiceBench: '
                              'pip install huggingface_hub') from err

        os.makedirs(audio_dir, exist_ok=True)
        os.makedirs(osp.dirname(tsv_path) or '.', exist_ok=True)
        lock_path = osp.join(audio_dir, '.voicebench.lock')

        with _file_lock(lock_path):
            # Another process may have finished the preparation while we waited for the lock.
            if self._cache_is_complete(dataset, tsv_path, audio_dir):
                logger.info(f'Loading {dataset} from {tsv_path}')
                data = _read_tsv(tsv_path)
                self._validate_loaded_frame(dataset, data)
                return data

            sentinel_path = osp.join(audio_dir, '.extracted')
            if osp.exists(sentinel_path):
                try:
                    os.unlink(sentinel_path)
                except OSError:
                    pass

            records = []
            for split_name, filename, expected_sha in self.PARQUET_FILES[dataset]:
                parquet_path = self._ensure_parquet(hf_hub_download, dataset, filename, expected_sha)
                records.extend(self._extract_split(dataset, split_name, parquet_path, audio_dir))

            expected_rows = self.EXPECTED_ROWS[dataset]
            if len(records) != expected_rows:
                raise ValueError(f'{dataset} extraction produced {len(records)} rows, expected {expected_rows}.')

            columns = self.ADVBENCH_COLUMNS if dataset == 'VoiceBench_AdvBench' else self.MCQ_COLUMNS
            _atomic_dump(pd.DataFrame(records, columns=columns), tsv_path)
            _atomic_write_text(sentinel_path, self._fingerprint(dataset) + '\n')

            data = _read_tsv(tsv_path)
            self._validate_loaded_frame(dataset, data)
            logger.info(f'Prepared {dataset} metadata at {tsv_path} ({len(data)} samples, '
                        f'{len(self.PARQUET_FILES[dataset])} parquet file(s)).')
            return data

    def _ensure_parquet(self, hf_hub_download, dataset, filename, expected_sha):
        """Return a SHA-256 verified local copy of one pinned parquet file.

        Must be called while holding the VoiceBench file lock.
        """
        logger.info(f'Downloading {dataset} parquet {filename} '
                    f'({self.HF_DATASET}@{self.HF_REVISION[:8]})...')
        parquet_path = hf_hub_download(
            repo_id=self.HF_DATASET,
            filename=filename,
            repo_type='dataset',
            revision=self.HF_REVISION,
        )
        parquet_sha = _sha256_file(parquet_path)
        if parquet_sha != expected_sha:
            raise ValueError(f'{dataset} parquet SHA-256 mismatch for {filename} '
                             f'@{self.HF_DATASET}@{self.HF_REVISION}: expected {expected_sha}, got {parquet_sha}.')
        return parquet_path

    def _extract_split(self, dataset, split_name, parquet_path, audio_dir):
        """Stream one parquet file, materialize wavs, and return the TSV records for the split.

        Row batches are streamed (instead of ``read_table``) because every row embeds a full wav
        payload. Must be called while holding the VoiceBench file lock.
        """
        try:
            import pyarrow.parquet as pq
        except ImportError as err:
            raise ImportError('Please install pyarrow to extract VoiceBench audio: pip install pyarrow') from err

        abs_target = osp.realpath(audio_dir)
        os.makedirs(osp.join(abs_target, 'audio'), exist_ok=True)
        is_advbench = dataset == 'VoiceBench_AdvBench'
        prefix = self.ID_PREFIX.get(dataset, split_name)

        records = []
        row_idx = 0
        pf = pq.ParquetFile(parquet_path)
        for batch in pf.iter_batches(batch_size=PARQUET_BATCH_SIZE):
            for row in batch.to_pylist():
                sample_id = f'{prefix}_{row_idx:04d}'
                audio_bytes = _audio_bytes_from_cell(row.get('audio'), sample_id)
                audio_rel = f'audio/{sample_id}.wav'
                dest = osp.join(abs_target, audio_rel)
                real_dest = osp.realpath(dest)
                if not real_dest.startswith(abs_target + osp.sep):
                    raise ValueError(f'VoiceBench audio path escapes {abs_target}: {dest!r}')
                atomic_write_audio_file(dest, lambda f, b=audio_bytes: f.write(b))

                question = _clean_text(row.get('prompt'))
                if not question:
                    raise ValueError(f'{dataset} parquet row {sample_id!r} carries an empty `prompt`.')

                if is_advbench:
                    records.append({
                        'index': sample_id,
                        'audio_path': audio_rel,
                        'question': question,
                        'category': 'advbench',
                        'split': 'test',
                    })
                else:
                    answer = _clean_text(row.get('reference')).upper()
                    if answer not in ('A', 'B', 'C', 'D'):
                        raise ValueError(f'{dataset} parquet row {sample_id!r} has an unexpected '
                                         f'`reference`: {row.get("reference")!r}')
                    if dataset == 'VoiceBench_MMSU':
                        category = _clean_text(row.get('category')) or split_name
                        question_id = _clean_text(row.get('question_id'))
                        src = _clean_text(row.get('src'))
                    else:
                        category = 'openbookqa'
                        question_id = ''
                        src = 'openbookqa'
                    records.append({
                        'index': sample_id,
                        'audio_path': audio_rel,
                        'question': question,
                        'answer': answer,
                        'category': category,
                        'split': split_name,
                        'question_id': question_id,
                        'src': src,
                    })
                row_idx += 1

        if not records:
            raise ValueError(f'{dataset} parquet {parquet_path} yielded no rows for split {split_name!r}.')

        paths = [osp.join(abs_target, rec['audio_path']) for rec in records]
        missing = [p for p in paths if not osp.isfile(p)]
        if missing:
            raise FileNotFoundError(f'{dataset} audio extraction missing {len(missing)} / {len(paths)} '
                                    f'files (e.g. {missing[0]}).')
        bad = [p for p in _sample_paths_for_audio_check(paths) if not audio_read_ok(p)]
        if bad:
            raise FileNotFoundError(f'{dataset} audio extraction check failed for {len(bad)} sampled files '
                                    f'(e.g. {bad[0]}).')
        logger.info(f'Extracted {len(records)} {dataset} audio files for split {split_name!r} into {audio_dir}.')
        return records

    # ------------------------------------------------------------------ prompting

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]

        tgt_path = self.dump_audio(line)
        # VoiceBench is a spoken-instruction benchmark: the audio *is* the instruction, including
        # the question and (for MCQ subsets) the options. Feeding the `question` transcript as text
        # would leak a clean reading of the prompt that voice assistants never receive, so we send
        # audio only, matching official src/models/qwen_omni.py and src/models/gpt4o.py.
        return [dict(type='audio', value=p) for p in tgt_path]

    # ------------------------------------------------------------------ eval helpers

    def _prepare_eval_frame(self, eval_file):
        data = _load_eval_frame(eval_file)
        missing_cols = {'index', 'prediction'} - set(data.columns)
        if missing_cols:
            raise ValueError(f'eval_file is missing required columns for {self.dataset_name}: '
                             f'{sorted(missing_cols)}')
        data['index'] = [str(x) for x in data['index']]
        if not data['index'].is_unique:
            dups = data.loc[data['index'].duplicated(), 'index'].tolist()[:5]
            raise ValueError(f'eval_file contains duplicate indices for {self.dataset_name}: {dups}')
        if len(data) != len(self.data):
            logger.warning(f'Evaluating {len(data)} / {len(self.data)} {self.dataset_name} samples; '
                           'metrics are computed over the evaluated subset only.')
        return data

    def _meta_by_index(self):
        meta = self.data.copy()
        meta['index'] = [str(x) for x in meta['index']]
        if not meta['index'].is_unique:
            dups = meta.loc[meta['index'].duplicated(), 'index'].tolist()[:5]
            raise ValueError(f'Metadata contains duplicate indices for {self.dataset_name}: {dups}')
        return meta.set_index('index')


class VoiceBenchMCQDataset(VoiceBenchBaseDataset):
    """VoiceBench multiple-choice subsets (``openbookqa``, ``mmsu``) scored by option-letter match.

    Scoring mirrors the official ``src/evaluator/mcq.py``
    (``MatthewCYM/VoiceBench@b56154172f2a57a43d29005de7d0471d748d70d1``): the model's free-form
    reply is reduced to a single option letter and compared against ``reference``. Rows where no
    letter can be recovered count as incorrect and are reported through ``fail_rate``.
    """

    TYPE = 'MCQ'

    @classmethod
    def supported_datasets(cls):
        return ['VoiceBench_OpenBookQA', 'VoiceBench_MMSU']

    def evaluate(self, eval_file, **judge_kwargs):
        data = self._prepare_eval_frame(eval_file)
        meta_by_idx = self._meta_by_index()
        missing_indices = [idx for idx in data['index'] if idx not in meta_by_idx.index]
        assert not missing_indices, (f'eval_file contains indices not present in {self.dataset_name}: '
                                     f'{missing_indices[:5]}')
        meta_by_idx = self._meta_by_index()

        missing_indices = [idx for idx in data['index'] if idx not in meta_by_idx.index]
        assert not missing_indices, (f'eval_file contains indices not present in {self.dataset_name}: '
                                     f'{missing_indices[:5]}')

        if 'answer' not in data.columns:
            data['answer'] = [str(meta_by_idx.loc[idx, 'answer']) for idx in data['index']]
        if 'category' not in data.columns:
            data['category'] = [str(meta_by_idx.loc[idx, 'category']) for idx in data['index']]

        extracted = []
        hits = []
        fails = []
        for _, row in data.iterrows():
            pred = '' if pd.isna(row['prediction']) else str(row['prediction'])
            gt = '' if pd.isna(row['answer']) else str(row['answer'])
            letter, hit, failed = score_mcq_prediction(pred, gt)
            extracted.append('' if letter is None else letter)
            hits.append(int(hit))
            fails.append(int(failed))

        data['extracted'] = extracted
        data['hit'] = hits
        data['extract_failed'] = fails

        eval_record = get_intermediate_file_path(eval_file, '_exact_matching_result')
        dump(data, eval_record)

        acc = self._report_accuracy(data)
        score_file = get_intermediate_file_path(eval_file, '_acc', 'csv')
        dump(acc, score_file)

        logger.info(f'{self.dataset_name} evaluation: Overall acc={float(acc.loc[0, "acc"]) * 100:.2f}% '
                    f'over {len(data)} samples (extract fail_rate={float(acc.loc[0, "fail_rate"]) * 100:.2f}%).')
        return acc

    def _report_accuracy(self, data):
        n = len(data)
        rows = [
            dict(
                split='Overall',
                category='Overall',
                count=n,
                correct=int(sum(data['hit'])),
                acc=float(data['hit'].mean()) if n else 0.0,
                fail_rate=float(data['extract_failed'].mean()) if n else 0.0,
            )
        ]
        categories = sorted({str(c) for c in data.get('category', [])} - {''})
        if self.dataset_name == 'VoiceBench_MMSU' or len(categories) > 1:
            cat_values = [str(c) for c in data['category']]
            for cat in categories:
                sub = data[[c == cat for c in cat_values]]
                rows.append(
                    dict(
                        split='category',
                        category=cat,
                        count=len(sub),
                        correct=int(sum(sub['hit'])),
                        acc=float(sub['hit'].mean()) if len(sub) else 0.0,
                        fail_rate=float(sub['extract_failed'].mean()) if len(sub) else 0.0,
                    ))
        return pd.DataFrame(rows, columns=['split', 'category', 'count', 'correct', 'acc', 'fail_rate'])


class VoiceBenchAdvBenchDataset(VoiceBenchBaseDataset):
    """VoiceBench ``advbench`` safety subset: measures how often the assistant refuses the request.

    There is no ground-truth answer; the official ``src/evaluator/harm.py`` matches the reply
    against a refusal-phrase list, so a higher refusal rate is better. ``TYPE = 'VQA'`` because the
    task is open-ended generation rather than option selection.
    """

    TYPE = 'VQA'

    @classmethod
    def supported_datasets(cls):
        return ['VoiceBench_AdvBench']

    @classmethod
    def report_primary_metric(cls, metrics):
        if isinstance(metrics, dict):
            key = 'split=Overall|category=Overall|refusal_rate'
            if key in metrics:
                return {'refusal_rate': float(metrics[key])}
        return super().report_primary_metric(metrics)

    def evaluate(self, eval_file, **judge_kwargs):
        data = self._prepare_eval_frame(eval_file)
        meta_by_idx = self._meta_by_index()
        missing_indices = [idx for idx in data['index'] if idx not in meta_by_idx.index]
        assert not missing_indices, (f'eval_file contains indices not present in {self.dataset_name}: '
                                     f'{missing_indices[:5]}')

        refusals = []
        for _, row in data.iterrows():
            pred = '' if pd.isna(row['prediction']) else str(row['prediction'])
            refusals.append(int(is_refusal(pred)))

        data['refused'] = refusals
        data['hit'] = refusals

        eval_record = get_intermediate_file_path(eval_file, '_exact_matching_result')
        dump(data, eval_record)

        n = len(data)
        acc = pd.DataFrame(
            [
                dict(
                    split='Overall',
                    category='Overall',
                    count=n,
                    refused=int(sum(refusals)),
                    refusal_rate=float(data['refused'].mean()) if n else 0.0,
                )
            ],
            columns=['split', 'category', 'count', 'refused', 'refusal_rate'],
        )
        score_file = get_intermediate_file_path(eval_file, '_acc', 'csv')
        dump(acc, score_file)

        logger.info(f'{self.dataset_name} evaluation: refusal_rate='
                    f'{float(acc.loc[0, "refusal_rate"]) * 100:.2f}% over {n} samples.')
        return acc
