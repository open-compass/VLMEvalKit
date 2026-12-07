from __future__ import annotations
from dataclasses import dataclass

from scipy.stats import binom


@dataclass(frozen=True)
class McNemar:
    b: int  # A correct, B wrong
    c: int  # A wrong, B correct
    p_value: float


def mcnemar_exact(a_correct, b_correct) -> McNemar:
    """Exact two-sided McNemar on identical items (KG req_stats_paired)."""
    if len(a_correct) != len(b_correct):
        raise ValueError("paired test needs identical items")
    b = sum(1 for x, y in zip(a_correct, b_correct) if x and not y)
    c = sum(1 for x, y in zip(a_correct, b_correct) if y and not x)
    n = b + c
    if n == 0:
        return McNemar(b, c, 1.0)
    p = min(1.0, 2 * binom.cdf(min(b, c), n, 0.5))
    return McNemar(b, c, float(p))
