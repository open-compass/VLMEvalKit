# VLMEvalKit notes (verified against the pinned source and, since the fork, by running it)

Pinned upstream commit: `80641245e29fc4a97e538ad5ce85d1bba3ccc1cd` (Apache-2.0). Python 3.11, CPU torch, no GPU.
Line numbers are for this fork's `feat/guardrails` branch.

| Question | Finding | Where |
|---|---|---|
| Dataset base class | `ImageBaseDataset`: `load_data`, `build_prompt(line)`, abstract `evaluate(eval_file, **judge_kwargs)` | `vlmeval/dataset/image_base.py` |
| Required TSV columns | `index`, `question`, `image`/`image_path`; `index` coerced to int when all ints | `image_base.py` (`__init__`) |
| Registration | `build_dataset(name)` takes the FIRST class in `DATASET_CLASSES` whose `supported_datasets()` has the name; unknown names fall back to a custom class if `<LMUData>/<name>.tsv` exists | `vlmeval/dataset/__init__.py:407` (list), `:457` (`build_dataset`) |
| **VERIFIED (was UNVERIFIED)**: appended class is picked up by `run.py` end to end | yes, with one extra requirement: `run.py` does `from vlmeval.dataset import *`, so the class must also be bound in the module namespace (`__init__.py:405`) | `tests/guardbench/test_e2e_runpy.py` (all six tracks) |
| **VERIFIED**: real inference path, not a mirror | custom-prompt branch: `model.use_custom_prompt(dataset_name)` then `model.build_prompt(row, dataset=...)` then `model.generate(message=..., dataset=dataset_name)` | `vlmeval/inference.py:184-199` |
| **VERIFIED**: `generate()` gets no item index | only `message` and the dataset name; hence the custom-prompt route (ruling 31). Messages only allow `text/image/video` parts | `vlmeval/vlm/base.py` `generate`, `inference.py:199` |
| **VERIFIED**: evaluation call | `dataset.evaluate(result_file, **judge_kwargs)`; a dict result is logged with `json.dumps` | `run.py:1013` |
| **VERIFIED**: resume | only with `--reuse`; without it a fresh output directory is used | `run.py:666` |
| **VERIFIED**: prediction file location | `<work_dir>/<model>/<eval_id>/<model>_<dataset>.xlsx`, symlinked into `<work_dir>/<model>/`; files containing `<model>_<dataset>` in the name are symlinked too | `run.py:1050-1066` |
| **VERIFIED**: `LMUDataRoot()` falls back to `~/LMUData` when `$LMUData` does not exist | `vlmeval/guardbench/paths.py` creates it first | `vlmeval/smp/file.py:82-88` |
| `import vlmeval` without a GPU | works, ~12 s; see GUARDBENCH_CHANGES.md for the three install workarounds | measured |
| InternVL3.5-1B supported | `"InternVL3_5-1B"` -> `vlm.InternVLChat(model_path="OpenGVLab/InternVL3_5-1B", version="V2.0")` | `vlmeval/config.py:1331` |
| Where the InternVL LM forward runs | inside the HF remote-code `model.chat(...)` called from `generate_inner`; no VLMEvalKit line wraps it, so hooks go on `model.language_model.model.layers[i]` | `vlmeval/vlm/internvl/internvl_chat.py:472` |
| Native hidden-state hook | opt-in `output_hidden_layers`, default off | `internvl_chat.py:213,219,473`; `vlmeval/guardbench/hidden.py` |

## UNVERIFIED (still open)
- **Real InternVL3.5-1B weights**: `llm_config.num_hidden_layers` / `hidden_size` attribute names, `model.language_model.model.layers` path, and that the hook records the prefill last token. Covered only by the opt-in slow test `tests/guardbench/test_hidden_states_slow.py`, which was **skipped** (it needs the ~2 GB weights downloaded from Hugging Face; no download was authorised, and this host has about 2 GB free RAM). The fast tests use a fake model with the same attribute layout.
- `GuardedVLM.INTERLEAVE = True` was copied from `InternVLChat`; only exercised with the mock inner model.
- Real-model sparse-guard path in `GuardedVLM._hidden` (runs the inner `generate` once and reuses its output): fake-model only.
- Multi-GPU / `torchrun` (`WORLD_SIZE > 1`) behaviour of the guard log: single process only.
