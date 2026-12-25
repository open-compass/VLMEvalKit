# Polaris-Bench

[Polaris-Bench](https://github.com/google-deepmind/polaris-bench) evaluates visual reasoning
across 53 tasks. VLMEvalKit uses the [official test data](https://huggingface.co/datasets/google/polaris-bench)
(CC BY 4.0) and the authors' optional Python scorer. No judge model is required.

## Run

Install the scorer in your VLMEvalKit environment. The following revision was used for verification.

```bash
pip install git+https://github.com/google-deepmind/polaris-bench.git@42cfe4a2e21325dabdc4efa2f4168b29cffb42e1
python run.py --data PolarisBench --model Qwen2.5-VL-7B-Instruct
```

The first run downloads `polaris_bench.json` and `images.zip` (about 2.7 GB) from Hugging Face.
Allow additional space for the extracted PNGs under `$LMUData/images/PolarisBench`.
The dataset prompt contains one image and its original question. Each layout has its own reference.
The prediction key `task::index::question_type` matches the official evaluator.

## Read the results

- `Overall` is the official percentage across 10,800 questions. The per-layout percentages
  include 5,300 Cartesian and 5,300 Polar questions, plus 100 Hexagonal and 100 Octagonal
  word searches. `Cartesian - Polar` is the official drop in percentage points.
- `Both correct (%)` is an additional diagnostic. A pair counts only if the model answers
  both Cartesian and Polar versions of the same task and instance correctly.
- `Missing` counts absent rows, blank replies and failed inference markers. They count as
  incorrect. Duplicate or unrecognized prediction indices raise an error.

The `_rating.json` file preserves the full official report, including category and task
breakdowns. The `_results.tsv` file contains per-question `hit` and `missing` flags.
For repeated sampling with `--n-runs`, use the default XLSX format or `PRED_FORMAT=tsv`.
The shared [repeated-sampling wrapper](PassK.md) expects a table when splitting runs,
so use JSON only for single-run predictions.
