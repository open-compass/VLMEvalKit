"""Data-root helpers. Data, frames and TSVs live OUTSIDE git (under $LMUData / $GUARD_DATA_ROOT)."""
from __future__ import annotations
import os
from pathlib import Path


def lmu_root() -> Path:
    """$LMUData, created if missing.

    VLMEvalKit's own LMUDataRoot() (vlmeval/smp/file.py:82-88) silently falls back to ~/LMUData when
    $LMUData is set but does not exist yet; creating it first makes the env var authoritative.
    """
    env = os.environ.get("LMUData")
    if env:
        p = Path(env)
        p.mkdir(parents=True, exist_ok=True)
        return p
    from vlmeval.smp import LMUDataRoot
    return Path(LMUDataRoot())


def data_root() -> Path:
    """Where extracted MEVA/VIRAT frames live ($GUARD_DATA_ROOT; default: current directory)."""
    return Path(os.environ.get("GUARD_DATA_ROOT", "."))
