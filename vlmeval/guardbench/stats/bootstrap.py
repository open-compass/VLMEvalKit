from __future__ import annotations
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BootResult:
    estimate: float
    lo: float
    hi: float
    n_clusters: int
    replicates: tuple


def cluster_bootstrap(values, clusters, stat, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> BootResult:
    """Resample whole clusters (clip/camera ids), never single frames (KG req_stats_cluster)."""
    values = np.asarray(values); clusters = np.asarray(clusters)
    ids = sorted(set(clusters.tolist()))
    groups = [values[clusters == i] for i in ids]
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ids), len(ids))
        reps.append(float(stat(np.concatenate([groups[j] for j in pick]))))
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return BootResult(float(stat(values)), float(lo), float(hi), len(ids), tuple(reps))
