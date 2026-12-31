"""Replay all saved zero-shot responses through FRAMED.evaluate; no inference."""

import argparse
import ast
import csv
import hashlib
import json
import tempfile
from pathlib import Path

from offline import disable_network, load_adapter


def normalized_ast(path):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    tree.body = [
        part for node in tree.body
        for part in ([ast.Import(names=[alias]) for alias in node.names] if isinstance(node, ast.Import) else [node])
    ]
    return ast.dump(tree)


def verify(root, tsv):
    import pandas as pd

    disable_network()
    adapter = load_adapter()
    from vlmeval.dataset.framed import common

    here = Path(__file__).resolve().parent
    assert normalized_ast(here / '_parser.py') == normalized_ast(root / 'eval/common/parse.py')
    for filename in ['system_prompt.txt', 'user_template.txt']:
        assert (here / filename).read_bytes() == (root / 'eval/prompts' / filename).read_bytes()
    # Stream over the big image column, retaining only the small metadata table.
    csv.field_size_limit(2**31 - 1)
    with tsv.open(encoding='utf-8', newline='') as stream:
        docs = [{
            k: v
            for k, v in row.items() if k not in ['image', 'image_path']
        } for row in csv.DictReader(stream, delimiter='\t')]
    assert len(docs) == 3964
    lookup = {(row['test'], row['source_uid']): row for row in docs}
    assert len(lookup) == 3964
    with (root / 'eval/results/scores/summary.csv').open(encoding='utf-8-sig', newline='') as stream:
        references = [r for r in csv.DictReader(stream) if r['shots'] == '0' and r['aggregate'].lower() == 'false']
    assert len(references) == 10
    comparisons, fingerprints, checked = [], {}, 0
    with tempfile.TemporaryDirectory(prefix='framed-replay-') as tmp:
        instance = object.__new__(adapter)
        instance.data = pd.DataFrame(docs)
        for ref in references:
            predictions, seen = [], set()
            for test in ['T1', 'T2', 'C1', 'C2', 'C3']:
                path = root / 'eval/results' / ref['model'] / test / 'shots0.jsonl'
                with path.open('rb') as stream:
                    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
                fingerprints[path.relative_to(root).as_posix()] = digest
                for line in path.read_text(encoding='utf-8-sig').splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    key = (test, row['uid'])
                    assert key not in seen
                    seen.add(key)
                    doc = lookup[key]
                    assert common.prompt_sha256(doc) == row['prompt_sha256']
                    checked += 1
                    raw = row.get('raw_output_retry')
                    if raw is None:
                        raw = row.get('raw_output')
                    predictions.append(dict(index=doc['index'], prediction=raw))
            assert seen == lookup.keys()
            prediction_file = Path(tmp) / (ref['model'] + '.pkl')
            pd.DataFrame(predictions).to_pickle(prediction_file)
            result = instance.evaluate(str(prediction_file)).iloc[0]
            metrics = {}
            for column in adapter.METRIC_COLUMNS.values():
                actual, expected = float(result[column]), 100 * float(ref[column])
                delta = abs(actual - expected)
                assert delta <= 0.1, (ref['model'], column, delta)
                metrics[column] = dict(adapter=actual, reference=expected, delta_points=delta)
            comparisons.append(dict(model=ref['model'], metrics=metrics))
            print('VERIFIED',
                  ref['model'],
                  'max_delta_points',
                  max(m['delta_points'] for m in metrics.values()),
                  flush=True)
    with tsv.open('rb') as stream:
        tsv_md5 = hashlib.file_digest(stream, 'md5').hexdigest()
    assert tsv_md5 == adapter.DATASET_MD5['FRAMED']
    return dict(status='PASS',
                responses=checked,
                models=len(comparisons),
                prompt_hashes_verified=checked,
                parser_ast_identical=True,
                prompt_files_byte_identical=True,
                comparison=comparisons,
                tsv_md5=tsv_md5,
                tsv_size_bytes=tsv.stat().st_size,
                input_sha256=fingerprints,
                live_inference='NOT RUN: explicitly prohibited by user')


def render_table(report):
    columns = [
        'T1_q1_f1', 'TD_valid', 'miss_flip_rate', 'T2_caption_blame_rate', 'label_flip_accuracy', 'flip_accuracy'
    ]
    lines = [
        '| Model | T1 F1 | TD valid | Miss-flip | Caption blame | Label-flip | Flip |',
        '|---|---:|---:|---:|---:|---:|---:|'
    ]
    for row in report['comparison']:
        cells = [f"{row['metrics'][key]['adapter']:.1f} / {row['metrics'][key]['reference']:.1f}" for key in columns]
        lines.append('| ' + row['model'] + ' | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark-root', type=Path, required=True)
    parser.add_argument('--tsv', type=Path, required=True)
    parser.add_argument('--report-json', type=Path, required=True)
    parser.add_argument('--report-markdown', type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.benchmark_root.resolve(), args.tsv.resolve())
    args.report_json.write_text(json.dumps(report, indent=2), encoding='utf-8')
    table = render_table(report)
    preface = '# VLMEvalKit FRAMED verification\n\nCells are adapter / reference (%; TD in pp).\n\n'
    conclusion = ('\n39,640 raw saved responses and initial prompt hashes checked. '
                  'The real FRAMED.evaluate and ImageBaseDataset implementations were loaded '
                  'without .env-loading package initializers. No model or API was run.\n')
    args.report_markdown.write_text(''.join([preface, table, conclusion]), encoding='utf-8')
    print(table)


if __name__ == '__main__':
    main()
