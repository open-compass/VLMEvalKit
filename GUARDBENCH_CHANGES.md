# GUARDBENCH_CHANGES — changes to upstream VLMEvalKit

Upstream: `open-compass/VLMEvalKit`, pinned at `80641245e29fc4a97e538ad5ce85d1bba3ccc1cd`
(`feat(dataset): integrate DominoBench (#1904)`). Branch: `feat/guardrails`.

All guardbench code lives in new paths: `vlmeval/guardbench/`, `vlmeval/dataset/guardbench/`, `scripts/guardbench/`,
`tests/guardbench/`, `docs/guardbench/`, `.github/workflows/guardbench.yml`. `tests/guardbench/test_fork_pin.py` enforces
that every other changed path is listed below (as a backticked path).

## Upstream files touched

| Path | Change | Reason |
|---|---|---|
| `.gitignore` | `/tests/` → `/tests/*` + `!/tests/guardbench/` | upstream ignores all of `tests/`, which would silently drop `tests/guardbench` from commits |
| `vlmeval/vlm/internvl/internvl_chat.py` | `__init__` (l.212, l.219): opt-in `output_hidden_layers` kwarg, attaches `vlmeval.guardbench.hidden` recorder; `generate_inner` (l.473): resets recorder per item. All guarded by `is not None`, so default behaviour is unchanged | sparse guards need last-token hidden states |
| `vlmeval/dataset/__init__.py` | licence gate on the custom-TSV fallback in `build_dataset` (`assert_not_excluded`); import + `globals().update` of the classes (needed by run.py's `from vlmeval.dataset import *`) + `GUARD_CLASSES` appended to `DATASET_CLASSES` (l.404-408) | native registration of the guardrail datasets; `build_dataset` finds them before the custom-TSV fallback |
| `vlmeval/config.py` | import + `model_groups.append(GUARD_MODELS)` before the `supported_VLM.update` loop | registers `InternVL3_5-1B-{S0..S2H}` and `GuardMock-{S0..S2H}` guarded models |
| `vlmeval/vlm/guarded_vlm.py` | new file (not an edit of upstream code) | `GuardedVLM(BaseModel)` + registry; lives beside the other model classes as the plan specifies |
| `.gitignore` (2nd edit) | `!/vlmeval/guardbench/data/` | upstream ignores any directory named `data`, which silently untracked `vlmeval/guardbench/data/` |
| `.pre-commit-config.yaml` | flake8 `exclude` extended with the guardbench paths | guardbench code is written compactly (one-line guards/scorers, semicolons); isort, yapf and the whitespace hooks still run on it |
| `README.md` | 4-line note at the top pointing to `docs/guardbench/README.md` | tell readers what this fork adds |
| `NOTICE` | new file (not present upstream) | Apache-2.0 §4: state this project's modifications |

## Environment findings (Task 1, Step 5)

Measured on Linux, Python 3.11.18 (conda), `torch 2.15.0+cpu`, no GPU.

- `import vlmeval` **works without a GPU**; ~12 s wall (two runs: 12.7 s, 11.7 s), `torch.cuda.is_available()` is False.
- It prints a non-fatal error log: `.env` file not found.
- `pip install -r requirements.txt` needed three workarounds:
  - `polygon3` fails to build a wheel here (no usable C build toolchain/headers); skipped. `import vlmeval` works without it (use by specific datasets only — UNVERIFIED which).
  - `requirements.txt` pulls `torchvision` from PyPI (CUDA build) which breaks against CPU torch (`operator torchvision::nms does not exist`); fix: reinstall `torchvision` from the CPU index.
  - `rouge_score` is imported at `vlmeval/dataset/utils/mmlongbench_metrics.py:15` but `requirements.txt` lists `rouge`; install `rouge_score` explicitly.
- Consequence for CI (Decision 3, chosen = CPU torch wheel): CI must install CPU `torch` + CPU `torchvision` first, then the requirements minus `polygon3`, plus `rouge_score`.

## Task 4 finding: where the InternVL LM forward runs

`InternVLChat.generate_inner` (`internvl_chat.py:472`) calls the HF remote-code model's `chat(...)`
(`self.model.chat`, trust_remote_code), which runs the language-model forward outside this repo. So no
line in the VLMEvalKit file wraps the forward; the hook is instead registered with
`register_forward_hook` on `self.model.language_model.model.layers[i]` (`vlmeval/guardbench/hidden.py`).
Layer count and width come from `model.config.llm_config`. Real-weights confirmation is the `slow` test
(`tests/guardbench/test_hidden_states_slow.py`); attribute names there remain UNVERIFIED until it runs.
