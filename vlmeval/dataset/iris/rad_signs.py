"""T2 RAD-Signs (KG bm_rad_signs): native VLMEvalKit dataset (new file; RAD)."""
from .base import RADBase


class RADSigns(RADBase):
    STEM = "RAD_SIGNS"
    TRACK = "t2"
