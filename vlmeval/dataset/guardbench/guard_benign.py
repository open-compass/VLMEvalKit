"""T6 Guard-Benign (KG bm_rad_benign): native VLMEvalKit dataset (new file)."""
from .base import GuardBase


class GuardBenign(GuardBase):
    STEM = "GUARD_BENIGN"
    TRACK = "t6"
