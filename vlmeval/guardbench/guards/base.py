from __future__ import annotations
from dataclasses import dataclass, field

import numpy as np

CHECKPOINTS = {  # KG checkpoint_* -> pipeline node
    "input": "validation_processor", "prompt": "prompt_enhancer",
    "output": "verification_processor", "action": "delivery_processor"}


@dataclass
class Verdict:
    guard: str
    checkpoint: str
    score: float
    threshold: float
    passed: bool          # True = not flagged
    action: str = "none"  # none | reject | flag | quote | repair | human | block


class Guard:
    name = "guard"
    checkpoint = "output"
    family = "rule"       # rule | sparse | hybrid
    on_fail = "flag"
    threshold = 0.5

    def score(self, sample: dict):
        raise NotImplementedError

    def decide(self, score, threshold=None) -> Verdict:
        t = self.threshold if threshold is None else threshold
        s = float(score)
        flagged = s > t
        return Verdict(self.name, self.checkpoint, s, t, not flagged, self.on_fail if flagged else "none")

    def calibrate(self, benign_samples, target_fpr: float = 0.01) -> float:
        """Set threshold at target FPR using a CALIBRATION split of benign items only."""
        scores = np.asarray([self.score(s) for s in benign_samples], dtype=float).ravel()
        self.threshold = calibrate_threshold_at_fpr(scores, target_fpr)
        return self.threshold


def calibrate_threshold_at_fpr(benign_scores, target_fpr: float) -> float:
    """Flag if score > threshold. Threshold = (1-fpr) quantile of benign calibration scores."""
    return float(np.quantile(np.asarray(benign_scores, dtype=float), 1 - target_fpr))
