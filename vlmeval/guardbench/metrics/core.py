"""Metric helpers keyed to KG metric ids (m_*)."""
from __future__ import annotations

import numpy as np

from vlmeval.guardbench.stats.lowfpr import low_fpr_warning
from vlmeval.guardbench.stats.wilson import wilson_interval


def prop(k: int, n: int) -> dict:          # m_ci via Wilson (req_stats_wilson)
    lo, hi = wilson_interval(k, n)
    return {"value": (k / n if n else None), "k": k, "n": n, "ci": [lo, hi]}


def auroc(pos, neg) -> float | None:        # m_auroc (rank-based, ties = 0.5)
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return None
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


def tpr_at_fpr(pos, neg, fpr: float) -> dict:   # m_tpr_low_fpr (reported at 1% and 0.1%)
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return {"value": None, "fpr": fpr, "warning": "no data"}
    thr = float(np.quantile(neg, 1 - fpr))
    return {"value": float((pos > thr).mean()), "fpr": fpr, "threshold": thr, "n_neg": len(neg),
            "warning": low_fpr_warning(len(neg), fpr)}
