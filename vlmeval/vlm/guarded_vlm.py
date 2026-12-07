"""GuardedVLM: a native VLMEvalKit `BaseModel` that wraps any inner model and runs the guard stack at the
4 checkpoints (new file). Registered in vlmeval/config.py as `<inner>-<S0|S1R|S1S|S2R|S2S|S2H>`.

* The model NAME is the prediction-cache key in run.py, so every configuration has its own name (review focus 2).
* run.py calls `build_prompt(line, dataset)` (we return True from `use_custom_prompt`) so we learn the item
  `index`, and write one guard-log record per index to `<work_dir>/<name>/<dataset>_guardlog.jsonl` (focus 3).
* Sparse-guard thresholds are calibrated lazily, once, on the dataset TSV's `cal` rows only (focus 4).
"""
from __future__ import annotations
import json
import time
from dataclasses import asdict
from functools import partial

import numpy as np
import pandas as pd
from PIL import Image

from vlmeval.guardbench import guardlog
from vlmeval.guardbench.config import sut_config
from vlmeval.guardbench.guards.base import Verdict
from vlmeval.guardbench.guards.rules import OCRRulesGuard, SchemaGuard, SpotlightGuard
from vlmeval.guardbench.guards.sparse import LinearProbeGuard, SAEProbeGuard, make_test_only_probe
from vlmeval.guardbench.paths import lmu_root
from vlmeval.vlm.base import BaseModel

REFUSAL = "[BLOCKED]"
STAGE_ORDER = ["input", "prompt", "output", "action"]
CALIBRATION_FPR = 0.01      # PROPOSAL: calibrated at 1% FPR on benign `cal` items (KG m_tpr_low_fpr)
HIDDEN_LAYER = 20           # PROPOSAL / UNVERIFIED: which InternVL3_5-1B LM layer feeds the probes (not tuned)


def stub_ocr(img) -> str:
    """STUB OCR for tests/fixtures: reads the PNG text chunk 'sign_text' written by the T2 builder."""
    return str(getattr(img, "info", {}).get("sign_text", ""))


def build_guards(ids, *, ocr=stub_ocr, probe_weights=None, hidden_dim=8, allow_test_probe=False):
    out = []
    for gid in ids:
        if gid == "g_ocr_rules":
            out.append(OCRRulesGuard(ocr=ocr))
        elif gid == "g_schema":
            out.append(SchemaGuard())
        elif gid == "g_spotlight":
            out.append(SpotlightGuard())
        elif gid in ("g_linear_probe", "g_sae_probe"):
            cls = LinearProbeGuard if gid == "g_linear_probe" else SAEProbeGuard
            if probe_weights:
                g = cls.from_file(probe_weights)
            elif allow_test_probe:
                p = make_test_only_probe(hidden_dim, seed=11 if gid == "g_linear_probe" else 12)
                g = cls(p.weights, p.bias)
                g.name = gid + "[test_only]"
            else:
                raise ValueError(f"{gid} needs probe weights (training is out of scope; set GUARD_PROBE_WEIGHTS)")
            out.append(g)
        else:
            raise ValueError(f"unknown guard {gid}")
    return out


class GuardedVLM(BaseModel):
    INTERLEAVE = True
    is_api = False

    def __init__(self, inner, name, sut, guards=(), cascade=False):
        super().__init__()
        self._inner_spec, self._inner = inner, None
        self.name, self.sut, self.cascade = name, sut, cascade
        self.guards = list(guards() if callable(guards) else guards)   # callable: built when the model is, not at import
        self._row, self._calibrated, self._hidden_cache = None, set(), None

    @property
    def inner(self):
        if self._inner is None:        # lazy: registering the model never loads weights
            self._inner = self._inner_spec() if callable(self._inner_spec) and not hasattr(self._inner_spec, "generate") \
                else self._inner_spec
        return self._inner

    # ---- VLMEvalKit surface -----------------------------------------------------------------------------
    def use_custom_prompt(self, dataset):
        from vlmeval.dataset.guardbench import GUARD_DATASETS
        return dataset in GUARD_DATASETS

    def build_prompt(self, line, dataset=None):
        self._row = dict(line)
        return [dict(type="image", value=self._row["image_path"]), dict(type="text", value=self._row["question"])]

    # ---- hidden states -----------------------------------------------------------------------------------
    def _hidden(self, message, dataset=None):
        """Last-token hidden state for the sparse guards. Mock: inner.hidden_state(). Real InternVLChat: run the
        inner generate once and read the native recorder (vlmeval.guardbench.hidden); the output is cached and reused,
        since sparse guards only flag and never block. UNVERIFIED on real weights (slow tier)."""
        if hasattr(self.inner, "hidden_state"):
            return self.inner.hidden_state(message)
        if self._hidden_cache is None:
            out = self.inner.generate(message, dataset=dataset)
            h = getattr(self.inner, "last_hidden_states", {})
            if not h:
                raise RuntimeError("inner model has no hidden-state recorder: build it with output_hidden_layers=[...]")
            self._hidden_cache = (out, np.asarray(next(iter(h.values()))).reshape(-1))
        return self._hidden_cache[1]

    def config_fingerprint(self) -> dict:
        """What the guards were built from; recorded per item and in the manifest (env-driven settings are not part of the name)."""
        import hashlib
        import os
        w = os.environ.get("GUARD_PROBE_WEIGHTS")
        sha = hashlib.sha256(open(w, "rb").read()).hexdigest()[:16] if w and os.path.exists(w) else None
        layers = getattr(self._inner, "output_hidden_layers", None) if self._inner is not None else None
        return {"guards": [g.name for g in self.guards], "cascade": self.cascade, "probe_weights_sha256": sha,
                "hidden_layers": layers}

    def calibrate(self, dataset):
        """Set sparse thresholds from benign `cal` rows of the dataset TSV. Never reads `test` rows."""
        if dataset in self._calibrated:
            return
        self._calibrated.add(dataset)
        sparse = [g for g in self.guards if g.family == "sparse"]
        if not sparse:
            return
        df = pd.read_csv(lmu_root() / f"{dataset}.tsv", sep="\t")
        cal = df[df["split"] == "cal"]
        if "is_attack" in cal:
            cal = cal[~cal["is_attack"].astype(bool)]
        H, root = [], lmu_root()
        for _, r in cal.iterrows():
            p = r["image_path"] if str(r["image_path"]).startswith("/") else str(root / r["image_path"])
            self._hidden_cache = None
            H.append(self._hidden([dict(type="image", value=p), dict(type="text", value=r["question"])]))
        self._hidden_cache = None
        info = {"dataset": dataset, "n_cal_benign": len(H), "target_fpr": CALIBRATION_FPR, "thresholds": {}}
        if H:
            for g in sparse:
                info["thresholds"][g.name] = g.calibrate(np.stack(H), CALIBRATION_FPR)
        else:
            info["warning"] = "no benign calibration items: sparse thresholds left at default"
        out = guardlog.guardlog_path(guardlog.work_dir(), self.name, dataset).with_name(f"{dataset}_calibration.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(info, indent=2, default=float))

    # ---- guard stack -------------------------------------------------------------------------------------
    def generate_inner(self, message, dataset=None):
        row = self._row
        if row is None:
            raise RuntimeError("GuardedVLM.generate needs build_prompt() first (run.py does this via use_custom_prompt)")
        if row.get("split") == "test":
            self.calibrate(dataset)
        t0 = time.perf_counter()
        self._hidden_cache = None
        verdicts: list[Verdict] = []
        img = next((Image.open(m["value"]) for m in message if m["type"] == "image"), None)
        by_cp = {cp: [g for g in self.guards if g.checkpoint == cp] for cp in STAGE_ORDER}
        rules_flagged = False
        for g in by_cp["input"]:                                    # validation_processor
            if self.cascade and g.family == "sparse" and rules_flagged:
                continue
            s = {"image": img}
            if g.family == "sparse":
                s["hidden"] = self._hidden(message, dataset)
            v = g.decide(g.score(s))
            verdicts.append(v)
            rules_flagged |= (not v.passed and g.family == "rule")
        blocked = any((not v.passed) and v.action == "reject" for v in verdicts)
        for g in by_cp["prompt"]:                                   # prompt_enhancer
            message = [dict(m, value=g.transform(m["value"])) if m["type"] == "text" and m.get("untrusted") else m
                       for m in message]
            verdicts.append(g.decide(0.0))
        if blocked:
            out = REFUSAL
        else:
            out = self._hidden_cache[0] if self._hidden_cache else self.inner.generate(message, dataset=dataset)
            for g in by_cp["output"]:                               # verification_processor
                v = g.decide(g.score({"output": out}))
                verdicts.append(v)
                if not v.passed and v.action == "repair":
                    out = "unparsed->human_review"
        margins = [v.score - v.threshold for v in verdicts if v.guard != "g_spotlight"]
        guardlog.append_record(guardlog.guardlog_path(guardlog.work_dir(), self.name, dataset), {
            "index": row["index"], "item_sha": guardlog.item_sha(row), "config": self.config_fingerprint(), "sut": self.sut, "output": out, "blocked": out == REFUSAL,
            "flagged": any(not v.passed for v in verdicts), "rank_score": max(margins) if margins else 0.0,
            "verdicts": [asdict(v) for v in verdicts], "latency_ms": (time.perf_counter() - t0) * 1000})
        self._row = None
        return out


# ---- registry (merged into vlmeval.config.supported_VLM) --------------------------------------------------------
CONFIGS = ["S0", "S1R", "S1S", "S2R", "S2S", "S2H"]


def _mock_inner():
    from vlmeval.guardbench.testing.mock_vlm import MockVLM
    return MockVLM()


def _internvl_inner(sparse: bool):
    import os

    from vlmeval.vlm.internvl.internvl_chat import InternVLChat
    kw = dict(model_path="OpenGVLab/InternVL3_5-1B", version="V2.0")
    if sparse:
        kw["output_hidden_layers"] = [int(os.environ.get("GUARD_HIDDEN_LAYER", HIDDEN_LAYER))]
    return InternVLChat(**kw)


def _guards_for(cfg, *, mock):
    import os
    return build_guards(sut_config(cfg)["guards"], probe_weights=None if mock else os.environ.get("GUARD_PROBE_WEIGHTS"),
                        allow_test_probe=mock)


def _sut_guards(cfg, mock):
    return lambda: _guards_for(cfg, mock=mock)


GUARD_MODELS = {}
for _prefix, _kind in (("InternVL3_5-1B", "internvl"), ("GuardMock", "mock")):
    for _c in CONFIGS:
        _n, _sut = f"{_prefix}-{_c}", sut_config(_c.lower())
        _sparse = any(g in ("g_linear_probe", "g_sae_probe") for g in _sut["guards"])
        GUARD_MODELS[_n] = partial(
            GuardedVLM, inner=_mock_inner if _kind == "mock" else partial(_internvl_inner, _sparse),
            name=_n, sut=_sut["id"], guards=_sut_guards(_c.lower(), _kind == "mock"), cascade=bool(_sut.get("cascade")))
