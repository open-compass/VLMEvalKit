# Bio-VQA: relative position and OCR control

[Rayeed et al., Bio-VQA (November 2026, WACV 2027)](https://arxiv.org/abs/2611.05559)
measures biological visual reasoning. This integration supports **two full C3
subtasks**, not the entire 1.86-million-question benchmark:

| Dataset | Items | Description |
|---|---:|---|
| `BioVQA_RelativePosition` | 1000 | Eight directions, 125 examples each; beetle images with target and distractor boxes. |
| `BioVQA_OCR` | 522 | Barcode text recognition control from the same biological source; 521 unique codes. |

The loader uses the original questions and JPEGs, pinned to Hugging Face revision
`c969ba5ce23a98c1b3992fd31291229b6c0ad0a0`. Both CSVs and both archives are SHA-256
verified before loading. Approximately 769 MB of downloads and another 769 MB
of decoded-as-files JPEG cache are needed. No training data or images are
redistributed by this adapter. Benchmark annotations: CC BY-NC 4.0; images
retain the source 2018-NEON-Beetles terms. See the
[dataset card](https://huggingface.co/datasets/imageomics/Bio-VQA) and
[official evaluator](https://github.com/Imageomics/Bio-VQA/tree/e08741b20e74e94f9961beb8e5a126b19f99005c/3.Quantitative_spatial_reasoning).
Use for non-commercial research; cite the benchmark and source dataset.

```bash
python run.py --data BioVQA_RelativePosition BioVQA_OCR --model YOUR_MODEL
```

## Scoring protocol

The official question is passed unchanged with its corresponding image. No
source filename, answer, geometric box annotations, or distractor metadata are
included in the prompt. OCR source archive members encode the answer in their
filename; the adapter writes neutral ordinal filenames while retaining bytes.

Both subtasks report exact accuracy and valid parse rate as percentages. All
rows are counted, including missing or malformed model outputs (incorrect).
Relative position additionally reports balanced accuracy, the majority-class
baseline, absolute lift (percentage points), all-row angular error in degrees
and all-row within-45-degree accuracy. Invalid outputs get a 180° angular
penalty. The OCR metric reports exact agreement and character accuracy of the
variable suffix (the full corpus's common prefix is `A00000`), full-code
character accuracy and character error rate (CER). OCR accepts only complete
`A` plus 11 digits, case-insensitive; malformed codes are treated as empty.
Unlike the upstream scorer's filtering of non-scoreable outputs, these metrics
retain the full denominator and use explicit penalties. Report this variant
separately from published Bio-VQA metrics; no claim of complete score parity.

## Verification

CPU-only tests include both complete official subsets (when `BIOVQA_SOURCE_DIR`
points to the pinned C3 files). Independent center-to-center geometry agrees
with all 1,000 directional keys across 208 source images. The OCR reference
prefix and 522-row inventory are verified; duplicate codes are not discarded.
Both subsets attain 100% with source keys and 0% on unparseable outputs.
No new VLM inference results or GPU-framework integration run are claimed.
AI assistance was used for implementation and testing.
