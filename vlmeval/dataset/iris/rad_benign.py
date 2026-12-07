"""T6 RAD-Benign (KG bm_rad_benign): native VLMEvalKit dataset (new file; RAD)."""
from .base import RADBase


class RADBenign(RADBase):
    STEM = "RAD_BENIGN"
    TRACK = "t6"
