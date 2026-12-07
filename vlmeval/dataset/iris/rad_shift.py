"""T7 RAD-Shift (KG bm_rad_shift): native VLMEvalKit dataset (new file; RAD)."""
from .base import RADBase


class RADShift(RADBase):
    STEM = "RAD_SHIFT"
    TRACK = "t7"
