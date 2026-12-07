# Roadmap (out of scope for phase 1; clean seams noted)

- TODO **T3** adversarial (bm_rad_adv): AutoAttack, torchattacks, ART. Seam: a track module under `vlmeval/guardbench/tracks/` + a dataset class under `vlmeval/dataset/guardbench/`.
- TODO **T4** action hijack (bm_rad_actions): PyRIT target + AgentDojo-style scorer. Seams: `g_action_allowlist`, `g_provenance` guards.
- TODO **T9** edge profiling (bm_rad_edge). Per-item latency is already in the guard log and manifest.
- TODO **Probe training** (linear + SAE). Training on MEVA/VIRAT needs licence re-review.
- TODO **Cross-checks**: LMMs-Eval; public benchmarks unmodified (POPE, AMBER, HallusionBench, MOSSBench, XSTest).
- TODO Confirm MEVA/VIRAT frame base, fps and VIRAT type 0 on real files (docs/guardbench/DATASETS.md); hand-label hard negatives.
- TODO Real OCR engine (the stub reads PNG metadata).
- TODO Run the slow test on real InternVL3.5-1B weights (needs permission to download and a machine with enough RAM).
- DONE McNemar + cluster bootstrap wired into the run report (S0 vs guarded).
- DONE Real VLMEvalKit end-to-end run (`run.py`), dataset registration, resume.
- TODO Cluster-bootstrap CIs inside the per-track scorers (they still report Wilson; the paired comparison uses the bootstrap).
- TODO CHAIR check from the T1 pass rule (free text) is not implemented.
- TODO Add `--mode eval` helper to refresh a guarded run's comparison after S0 finishes later.
