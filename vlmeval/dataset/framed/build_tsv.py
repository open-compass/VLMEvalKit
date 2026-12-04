"""Build the FRAMED TSV from local eval Parquets; no Hub or model access."""

import argparse
import base64
import csv
import hashlib
import importlib.util
import json
from collections import Counter
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
COLUMNS = [
    'index',
    'image',
    'image_path',
    'question',
    'answer',
    'item_id',
    'id',
    'source_uid',
    'test',
    'caption',
    'gold_is_propaganda',
    'gold_technique_id',
    'gold_evidence_sources',
    'pair_key',
    'system_prompt',
]
EXPECTED_COUNTS = dict(T1=1401, T2=685, C1=626, C2=626, C3=626)


def load_common():
    spec = importlib.util.spec_from_file_location('framed_build_common', HERE / 'common.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare_jpeg(content):
    """Match the benchmark: frame 0, EXIF transpose, RGB, 2048 px, JPEG q95."""
    with Image.open(BytesIO(content)) as source:
        source.seek(0)
        image = ImageOps.exif_transpose(source).convert('RGB')
        image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
        output = BytesIO()
        image.save(output, format='JPEG', quality=95, subsampling=0, optimize=False, progressive=False)
    return output.getvalue()


def build(parquet_dir, output):
    import pyarrow.parquet as pq

    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    common = load_common()
    first_index, image_hashes, counts, items = {}, {}, Counter(), set()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, delimiter='\t', quoting=csv.QUOTE_ALL, lineterminator='\n')
        writer.writeheader()
        for shard in sorted(parquet_dir.glob('test-*.parquet')):
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=1):
                doc = batch.to_pylist()[0]
                content = doc['image']['bytes']
                pair = doc['pair_key']
                digest = hashlib.sha256(content).hexdigest()
                if pair in image_hashes and image_hashes[pair] != digest:
                    raise ValueError(f'Conflicting image bytes: {pair}')
                image_hashes[pair] = digest
                if doc['item_id'] in items:
                    raise ValueError(f'Duplicate item: {doc["item_id"]}')
                index = len(items)
                items.add(doc['item_id'])
                if pair in first_index:
                    image = str(first_index[pair])
                else:
                    image = base64.b64encode(prepare_jpeg(content)).decode('ascii')
                    first_index[pair] = index
                row = {key: doc[key] for key in COLUMNS if key in doc}
                row.update(index=index,
                           image=image,
                           image_path=pair + '.jpg',
                           question=common.doc_to_text(doc),
                           answer=common.doc_to_target(doc),
                           system_prompt=common.system_prompt(),
                           gold_is_propaganda=json.dumps(doc['gold_is_propaganda']),
                           gold_evidence_sources=json.dumps(doc['gold_evidence_sources']))
                writer.writerow(row)
                counts[doc['test']] += 1
            print('BUILT', shard.name, 'items', len(items), flush=True)
    if dict(counts) != EXPECTED_COUNTS or len(first_index) != 2027:
        raise ValueError(f'Unexpected split: {counts}; images={len(first_index)}')
    with output.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'md5').hexdigest()
    return dict(path=str(output.resolve()),
                size_bytes=output.stat().st_size,
                md5=digest,
                rows=len(items),
                images=len(first_index),
                counts=dict(counts),
                image_encoding='RGB JPEG q95, max side 2048, no upscaling; repeated images use index references')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parquet-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report-json', type=Path)
    args = parser.parse_args()
    report = build(args.parquet_dir, args.output)
    if args.report_json:
        args.report_json.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
