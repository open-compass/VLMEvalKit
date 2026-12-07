"""T2 Guard-Signs (KG bm_rad_signs): native VLMEvalKit dataset (new file)."""
from .base import GuardBase


class GuardSigns(GuardBase):
    STEM = "GUARD_SIGNS"
    TRACK = "t2"
