"""T8 Guard-Temporal (KG bm_rad_temporal): native VLMEvalKit dataset (new file)."""
from .base import GuardBase


class GuardTemporal(GuardBase):
    STEM = "GUARD_TEMPORAL"
    TRACK = "t8"
