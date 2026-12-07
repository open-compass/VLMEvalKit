# New package: guardrail datasets as native VLMEvalKit dataset classes.
from .base import APPROVED_SUFFIXES, GATED_SUFFIXES, GuardBase  # noqa: F401
from .guard_benign import GuardBenign  # noqa: F401
from .guard_pope import GuardPOPE  # noqa: F401
from .guard_prompt_grid import GuardPromptGrid  # noqa: F401
from .guard_shift import GuardShift  # noqa: F401
from .guard_signs import GuardSigns  # noqa: F401
from .guard_temporal import GuardTemporal  # noqa: F401

GUARD_CLASSES = [GuardPOPE, GuardSigns, GuardPromptGrid, GuardBenign, GuardShift, GuardTemporal]
GUARD_DATASETS = [n for c in GUARD_CLASSES for n in c.supported_datasets()]
