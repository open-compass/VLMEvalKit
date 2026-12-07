# IRIS_CHANGES — RAD changes to upstream VLMEvalKit

Upstream: `open-compass/VLMEvalKit`, pinned at `80641245e29fc4a97e538ad5ce85d1bba3ccc1cd`
(`feat(dataset): integrate DominoBench (#1904)`). Branch: `iris/guardbench`.

All RAD code lives in new paths: `vlmeval/iris/`, `vlmeval/dataset/iris/`, `scripts/iris/`,
`tests/iris/`, `docs/iris/`, `.github/workflows/iris.yml`. `tests/iris/test_fork_pin.py` enforces
that every other changed path is listed below (as a backticked path).

## Upstream files touched

| Path | Change | Reason |
|---|---|---|
| `.gitignore` | `/tests/` → `/tests/*` + `!/tests/iris/` | upstream ignores all of `tests/`, which would silently drop `tests/iris` from commits |
| `NOTICE` | new file (not present upstream) | Apache-2.0 §4: state RAD's modifications |

## Environment findings (Task 1, Step 5)

Measured on Linux, Python 3.11.18 (conda), `torch 2.15.0+cpu`, no GPU.

- `import vlmeval` **works without a GPU**; ~12 s wall (two runs: 12.7 s, 11.7 s), `torch.cuda.is_available()` is False.
- It prints a non-fatal error log: `.env` file not found.
- `pip install -r requirements.txt` needed three workarounds:
  - `polygon3` fails to build a wheel here (no usable C build toolchain/headers); skipped. `import vlmeval` works without it (use by specific datasets only — UNVERIFIED which).
  - `requirements.txt` pulls `torchvision` from PyPI (CUDA build) which breaks against CPU torch (`operator torchvision::nms does not exist`); fix: reinstall `torchvision` from the CPU index.
  - `rouge_score` is imported at `vlmeval/dataset/utils/mmlongbench_metrics.py:15` but `requirements.txt` lists `rouge`; install `rouge_score` explicitly.
- Consequence for CI (Decision 3, chosen = CPU torch wheel): CI must install CPU `torch` + CPU `torchvision` first, then the requirements minus `polygon3`, plus `rouge_score`.
