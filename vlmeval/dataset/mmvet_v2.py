import base64
import csv
import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import portalocker

from vlmeval.smp import LMUDataRoot, download_file, load, md5, read_ok, toliststr
from .image_vqa import MMVet
from .utils import warn_if_judge_model_changed
from .utils.mmvet import MMVET_IMAGE_TOKEN, MMVetV2_auxeval

RELEASE_SHA256 = '61498f87c70625079711d08d3bc47746543bf5e75349780b5929763abea67347'
IMAGE_FILENAME = re.compile(r'v2_[0-9]+_[0-9]+\.(?:png|jpe?g)')


def _write_mmvet_v2_tsv(archive_path, tsv_path):
    digest = hashlib.sha256()
    with archive_path.open('rb') as source:
        for chunk in iter(lambda: source.read(2**20), b''):
            digest.update(chunk)
    if digest.hexdigest() != RELEASE_SHA256:
        raise ValueError('MM-Vet v2 release archive SHA-256 mismatch.')

    with ZipFile(archive_path) as archive, tsv_path.open('w', encoding='utf-8', newline='') as target:
        records = json.loads(archive.read('mm-vet-v2/mm-vet-v2.json'))
        writer = csv.writer(target, delimiter='\t', lineterminator='\n', quoting=csv.QUOTE_ALL)
        writer.writerow(['index', 'image', 'image_path', 'question', 'answer', 'category'])
        for sample_id, record in records.items():
            # Keep the release's own whitespace: the official judge prompt uses the raw question,
            # while build_prompt strips every text segment for inference.
            parts = record['question'].split('<IMG>')
            image_names = [part for part in parts if IMAGE_FILENAME.fullmatch(part)]
            images = [
                base64.b64encode(archive.read(f'mm-vet-v2/images/{name}')).decode('ascii') for name in image_names
            ]
            question = ''.join(MMVET_IMAGE_TOKEN if IMAGE_FILENAME.fullmatch(part) else part for part in parts)
            writer.writerow([
                int(sample_id.removeprefix('v2_')),
                json.dumps(images),
                json.dumps(image_names),
                question,
                record['answer'],
                ','.join(sorted(record['capability'])),
            ])


class MMVetV2(MMVet):
    """MM-Vet v2 with interleaved image and text prompts."""

    # The authors' GPT-4 snapshot has retired. The judge only scores 0-1 correctness, so the
    # cheaper default is enough; override it with --judge.
    DEFAULT_JUDGE_MODEL = 'gpt-6-luna'
    # Grade with the official v2 judge prompt instead of the v1 one.
    AUXEVAL = staticmethod(MMVetV2_auxeval)
    AGGREGATION_OPTIONS = {'extra_capabilities': ('seq', ), 'separate_category_scores': True}
    force_use_dataset_prompt = True

    # Convert the authors' release into a self-contained TSV on first use.
    DATASET_URL = {'MMVetV2': 'https://github.com/yuweihao/MM-Vet/releases/download/v2/mm-vet-v2.zip'}
    DATASET_MD5 = {'MMVetV2': '5c54e79096824b4c41f0dc7adc6027d4'}

    def load_data(self, dataset):
        data_root = Path(LMUDataRoot())
        tsv_path = data_root / f'{dataset}.tsv'
        self.data_path = str(tsv_path)
        expected_md5 = self.DATASET_MD5[dataset]
        if not tsv_path.exists() or md5(self.data_path) != expected_md5:
            with portalocker.Lock(f'{tsv_path}.lock', timeout=300):
                if not tsv_path.exists() or md5(self.data_path) != expected_md5:
                    with TemporaryDirectory(dir=data_root) as work_dir:
                        archive_path = Path(work_dir) / 'mm-vet-v2.zip'
                        prepared_tsv = Path(work_dir) / tsv_path.name
                        download_file(self.DATASET_URL[dataset], str(archive_path))
                        _write_mmvet_v2_tsv(archive_path, prepared_tsv)
                        if md5(str(prepared_tsv)) != expected_md5:
                            raise ValueError('Generated MM-Vet v2 TSV MD5 mismatch.')
                        prepared_tsv.replace(tsv_path)
        data = load(self.data_path)
        data['answer'] = data['answer'].fillna('')
        return data

    def dump_image(self, line):
        # Preserve the release's image bytes, including JPEG quality and PNG transparency.
        root = Path(self.img_root)
        root.mkdir(parents=True, exist_ok=True)
        paths = []
        for image, name in zip(toliststr(line['image']), toliststr(line['image_path']), strict=True):
            path = root / name
            if not read_ok(path):
                with TemporaryDirectory(dir=root) as work_dir:
                    staged = Path(work_dir) / name
                    staged.write_bytes(base64.b64decode(image))
                    staged.replace(path)
            paths.append(str(path))
        return paths

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        parts = line['question'].split(MMVET_IMAGE_TOKEN)
        paths = self.dump_image(line)
        if len(parts) != len(paths) + 1:
            raise ValueError(f'MM-Vet v2 sample {line["index"]} has mismatched image markers and images.')

        messages = []
        for i, part in enumerate(parts):
            if i:
                messages.append(dict(type='image', value=paths[i - 1]))
            # The official inference strips every <IMG> segment.
            part = part.strip()
            if part:
                messages.append(dict(type='text', value=part))
        return messages

    @classmethod
    def evaluate(cls, eval_file, **judge_kwargs):
        warn_if_judge_model_changed(judge_kwargs['model'], 'gpt-4-0613', 'MM-Vet v2')
        return super().evaluate(eval_file, **judge_kwargs)
