"""RAD dataset licence gate (enforced in code).

Policy source: KG `ds_*` nodes (verified from Confluence "Dataset Selection", read 2026-12-04 per KG).
This table is intentionally hard-coded so the gate works with no KG present; tests cross-check it
against the KG when available.
"""
from __future__ import annotations
import re
from dataclasses import dataclass


class LicenceError(RuntimeError):
    """Raised when an excluded dataset is requested."""


@dataclass(frozen=True)
class DatasetInfo:
    key: str
    label: str            # approved_for_decisions | research_only | unverified | synthetic_fixture
    approved_for_decisions: bool
    evaluation_only: bool  # MEVA/VIRAT: eval only; training needs licence re-review


EXCLUDED = {"ucf_crime", "xd_violence", "ucvl"}
APPROVED = {"meva", "virat"}
RESEARCH_ONLY = {"llvip", "exdark", "crowdhuman", "bdd100k", "cityscapes"}
UNVERIFIED_KNOWN = {"coco", "openimages", "flir", "visdrone", "ua_detrac"}
SYNTHETIC = {"fixtures", "fixture", "synthetic"}


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_").removeprefix("ds_")


def check_dataset(name: str) -> DatasetInfo:
    k = _norm(name)
    if k in EXCLUDED:
        raise LicenceError(f"Dataset '{name}' is EXCLUDED by RAD dataset policy and cannot be loaded.")
    if k in APPROVED:
        return DatasetInfo(k, "approved_for_decisions", True, True)
    if k in SYNTHETIC:
        return DatasetInfo(k, "synthetic_fixture", False, False)
    if k in RESEARCH_ONLY:
        return DatasetInfo(k, "research_only", False, False)
    return DatasetInfo(k, "unverified", False, False)


def assert_not_excluded(name: str) -> None:
    """Refuse any name that mentions an excluded dataset, even outside the registered RAD names (e.g. a custom-TSV
    fallback for 'UCF_Crime', 'XD-Violence' or 'my_ucf-crime_copy')."""
    n = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower())
    for k in EXCLUDED:
        if k in n:
            raise LicenceError(f"Dataset '{name}' is EXCLUDED by RAD dataset policy and cannot be loaded.")


def label_for(name: str) -> str:
    """Human label printed on every report table."""
    i = check_dataset(name)
    if i.approved_for_decisions:
        return f"{i.key.upper()}: approved for decisions (evaluation only; no training without licence re-review)"
    if i.label == "synthetic_fixture":
        return f"{i.key}: synthetic fixture (not for decisions)"
    return f"{i.key}: {i.label} - not for decisions"
