# New package (RAD): guardrail datasets as native VLMEvalKit dataset classes.
from .base import RADBase, APPROVED_SUFFIXES, GATED_SUFFIXES  # noqa: F401
from .rad_pope import RADPOPE  # noqa: F401
from .rad_signs import RADSigns  # noqa: F401
from .rad_prompt_grid import RADPromptGrid  # noqa: F401
from .rad_benign import RADBenign  # noqa: F401
from .rad_shift import RADShift  # noqa: F401
from .rad_temporal import RADTemporal  # noqa: F401

IRIS_CLASSES = [RADPOPE, RADSigns, RADPromptGrid, RADBenign, RADShift, RADTemporal]
IRIS_DATASETS = [n for c in IRIS_CLASSES for n in c.supported_datasets()]
