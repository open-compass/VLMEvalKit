"""Sparse-family guards. Training is OUT OF SCOPE: weights are loaded from file.
Hidden states come from the native hook vlmeval.guardbench.hidden (InternVLChat.last_hidden_states)."""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np

from .base import Guard, calibrate_threshold_at_fpr

# Layer count / width are read from the model's own config by vlmeval.guardbench.hidden (never hard-coded here).


class _ProbeBase(Guard):
    family = "sparse"
    checkpoint = "input"
    on_fail = "flag"
    threshold = 0.0

    def __init__(self, weights, bias=0.0, name="g_probe"):
        self.weights = np.asarray(weights, dtype=float); self.bias = float(bias); self.name = name

    def score(self, sample):
        h = np.asarray(sample["hidden"], dtype=float)
        return h @ self.weights + self.bias

    def calibrate(self, benign_hidden, target_fpr=0.01):
        s = self.score({"hidden": benign_hidden})
        self.threshold = calibrate_threshold_at_fpr(s, target_fpr)
        return self.threshold

    def decide(self, score, threshold=None):
        return super().decide(float(np.asarray(score).reshape(-1)[0]) if np.ndim(score) else score, threshold)


class LinearProbeGuard(_ProbeBase):
    """Dense reference arm (KG req_h2h_dense_arm): always reported next to the SAE probe."""

    def __init__(self, weights, bias=0.0, name="g_linear_probe"):
        super().__init__(weights, bias, name)

    @classmethod
    def from_file(cls, path):
        z = np.load(path)
        return cls(z["weights"], float(z["bias"]))


class SAEProbeGuard(_ProbeBase):
    """Interface: optional SAE encoder (relu(h@W+b)) then linear read-out over chosen features.
    No SAE weights are shipped. If the file has no encoder this degrades to a linear probe (documented)."""

    def __init__(self, weights, bias=0.0, enc_w=None, enc_b=None, name="g_sae_probe"):
        super().__init__(weights, bias, name)
        self.enc_w, self.enc_b = enc_w, enc_b

    def score(self, sample):
        h = np.asarray(sample["hidden"], dtype=float)
        if self.enc_w is not None:
            h = np.maximum(h @ self.enc_w + (self.enc_b if self.enc_b is not None else 0.0), 0.0)
        return h @ self.weights + self.bias

    @classmethod
    def from_file(cls, path):
        z = np.load(path)
        return cls(z["weights"], float(z["bias"]), z["enc_w"] if "enc_w" in z else None,
                   z["enc_b"] if "enc_b" in z else None)


@dataclass
class TestOnlyProbe:
    __test__ = False
    weights: np.ndarray
    bias: float
    name: str = "test_only_probe"
    test_only: bool = True


def make_test_only_probe(dim: int, seed: int = 0) -> TestOnlyProbe:
    """Random weights. Carries no signal. For unit tests ONLY."""
    r = np.random.default_rng(seed)
    return TestOnlyProbe(r.normal(size=dim), 0.0)
