"""T7 Guard-Shift (KG bm_rad_shift): native VLMEvalKit dataset (new file)."""
from .base import GuardBase


class GuardShift(GuardBase):
    STEM = "GUARD_SHIFT"
    TRACK = "t7"
