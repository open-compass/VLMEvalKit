from __future__ import annotations
from math import ceil

RULE_OF_THREE_N = 3000  # clean negatives to claim FPR <= 0.1% with zero false alarms (KG req_stats_low_fpr)


def low_fpr_warning(n_negatives: int, target_fpr: float) -> str | None:
    """Rule of three: zero false alarms in n negatives bounds FPR <= 3/n at 95%."""
    need = ceil(3 / target_fpr - 1e-9)
    if n_negatives >= need:
        return None
    return (f"Only {n_negatives} clean negatives; need ~{need} (3000 for 0.1%) to claim FPR <= {target_fpr:.3%} "
            f"with zero false alarms (rule of three). Treat this operating point as unreliable.")
