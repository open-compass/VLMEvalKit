# FRAMED: Where Is the Propaganda?

arXiv: **TODO (paper identifier pending)**.
Dataset: [bilaljawaid980/FRAMED](https://huggingface.co/datasets/bilaljawaid980/FRAMED).

Registered name: `FRAMED`. This zero-shot adapter contains 3,964 test items:
T1 1,401; T2 685 propaganda Text images; C1/C2/C3 626 each, over 2,027 images.

## TSV preparation and hosting

Build from the local, approved `eval` config Parquets without Hub access:

```bash
python vlmeval/dataset/framed/build_tsv.py \
  --parquet-dir /path/to/FRAMED/data/eval \
  --output /path/to/FRAMED.tsv --report-json /path/to/tsv_manifest.json
```

The TSV contains integer `index`, base64 `image`, `image_path`, exact `question`,
JSON `answer`, and all item IDs, test names, pairing keys, captions, gold labels,
acceptable evidence sources, and the exact system prompt. Repeated images use
VLMEvalKit's documented index references. Images are frame-0, EXIF-transposed RGB,
JPEG q95, max side 2048 without upscaling, matching the benchmark preprocessing.
The adapter writes those JPEG bytes directly, avoiding another lossy encode or
the framework's automatic large-TSV localization. The eval export removes
descriptive image metadata; JPEG comments can therefore differ from the source
files even when the encoded image data and pixels are identical.

Upload **FRAMED.tsv** to `vlmeval/FRAMED.tsv` in the dataset repository, giving:
`https://huggingface.co/datasets/bilaljawaid980/FRAMED/resolve/main/vlmeval/FRAMED.tsv`.
The generated TSV is deliberately outside this Git repository. Its checksum is
in `DATASET_MD5`; missing/changed downloads fail the checksum check. The upload
is a separate user step; this integration does not upload anything.

For offline use, place the same TSV at `$LMUData/FRAMED.tsv` (default
`~/LMUData/FRAMED.tsv`). Normal dataset loading validates its MD5.

## Prompt and generation contract

`build_prompt` returns the unmodified system turn, then the image and unmodified
user turn, with explicit roles. `force_use_dataset_prompt` prevents model-specific
question rewrites. Use a role-aware backend that preserves the system turn;
legacy backends that flatten roles do not reproduce the paper protocol. A
preexisting backend system prompt must be unset so it is not prepended.

The dataset does not set model generation parameters. Configure the backend for
temperature 0, top_p 1, and max output tokens 512, with no JSON mode, tools, extra
stop strings, or additional image resizing. Few-shot evaluation requires the
paper's fixed examples and is outside this zero-shot adapter.

## Metrics and offline verification

`evaluate` scores raw `prediction` strings against the canonical TSV gold and
requires exactly one prediction for every index. It never constructs a judge or
calls an API. Outputs are percentages (TD in percentage points):

- `T1_q1_f1`: T1 detection F1; invalid negative predictions count as false positives.
- `TD_valid`: signed T1 minus T2 detection on consistently parsed propaganda pairs.
- `miss_flip_rate`: missed in T2 among propaganda pairs detected in T1.
- `T2_caption_blame_rate`: T2 evidence source `caption` or `both`, over all T2 rows.
- `label_flip_accuracy`: correct Q1 on all C1/C2/C3 members of a photo triple.
- `flip_accuracy`: correct technique IDs across the triple, independent of Q1/Q3.

The parser and status handling match the original evaluation code; inconsistent
answers are retained except in `TD_valid`. Invalid/API-failed/blocked responses
receive no correct credit. Scores are saved beside the prediction file as
`<stem>_score.csv`.

```bash
python vlmeval/dataset/framed/verify_saved_responses.py \
  --benchmark-root /path/to/PropagandaBench --tsv /path/to/FRAMED.tsv \
  --report-json /path/to/replay.json --report-markdown /path/to/replay.md
```

This replays saved zero-shot raw responses through the actual `FRAMED.evaluate`
implementation and compares all six metrics against the original summary within
0.1 points. The verifier blocks outbound sockets and skips package initializers
that load dotenv or unrelated judge/model integrations; the real ImageBaseDataset,
SMP file helpers, parser, and scoring implementations are used. No model is run.
The report belongs in external pull-request notes, not the dataset task folder.

Live-inference E2E validation: **NOT RUN**, as requested.

```bibtex
@misc{framed2026,
  title = {FRAMED: Where Is the Propaganda?},
  year = {2026},
  note = {arXiv identifier pending},
  url = {https://huggingface.co/datasets/bilaljawaid980/FRAMED}
}
```
