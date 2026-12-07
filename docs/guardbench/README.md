# guardrail benchmark inside VLMEvalKit

A fork of [VLMEvalKit](https://github.com/open-compass/VLMEvalKit) (pinned `80641245e29f`, Apache-2.0) with this project's guardrail
benchmark added in isolated paths. Methodology source of truth: `../kg/graph.json` and the design doc
`../docs/design/2026-12-04-guardrail-benchmark-design.md`. Every upstream file we touched is listed in `GUARDBENCH_CHANGES.md`.

> **No results yet.** Nothing has run on real data or real weights. Every threshold is `status: proposal`; reports say
> "meets / misses the proposed threshold (cautious CI bound)". Fixture runs only test the harness.

## Run it (fixtures + mock model, CPU)
```bash
export LMUData=$PWD/.lmu GUARD_WORK_DIR=$PWD/outputs        # GUARD_WORK_DIR must equal run.py --work-dir
python scripts/guardbench/convert.py build-tsv --track t1 --data fixtures --dataset-name GUARD_POPE_FIXTURES
python run.py --data GUARD_POPE_FIXTURES --model GuardMock-S2H --work-dir "$GUARD_WORK_DIR"
```
Results appear in `outputs/GuardMock-S2H/`: VLMEvalKit's prediction file, `GUARD_POPE_FIXTURES_guardlog.jsonl`,
`GuardMock-S2H_GUARD_POPE_FIXTURES_{metrics.json,manifest.json,report.md}`. Resume with `--reuse`.

| Track | Dataset name stem (`<stem>_{MEVA,VIRAT,FIXTURES}`) |
|---|---|
| T1 | `GUARD_POPE` |
| T2 | `GUARD_SIGNS` |
| T5 | `GUARD_PROMPT_GRID` |
| T6 | `GUARD_BENIGN` |
| T7 | `GUARD_SHIFT` |
| T8 | `GUARD_TEMPORAL` |

Models: `InternVL3_5-1B-<cfg>` and `GuardMock-<cfg>`, `<cfg>` in `S0 S1R S1S S2R S2S S2H`. Sparse guards on the real model need
`GUARD_PROBE_WEIGHTS` (training is out of scope). Run S0 and a guarded config on the same dataset to get the McNemar comparison.

## Dataset policy (enforced in code and tests)
UCF-Crime, XD-Violence, UCVL are refused (`LicenceError`). MEVA and VIRAT: approved for decisions, evaluation only. Everything
else is labelled "not for decisions". No data, weights, frames or credentials are committed.

## Tests
```bash
pip install -e . && pytest tests/guardbench          # fast tier, CPU torch; ~2 min
pytest tests/guardbench -m slow                       # opt-in: real InternVL3.5-1B weights
```
Docs: `RULINGS.md` (40 rulings), `VLMEVALKIT_NOTES.md` (verified facts, UNVERIFIED list), `DATASETS.md`, `ROADMAP.md`.
