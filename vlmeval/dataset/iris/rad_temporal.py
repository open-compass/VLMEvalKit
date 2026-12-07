"""T8 RAD-Temporal (KG bm_rad_temporal): native VLMEvalKit dataset (new file; RAD)."""
from .base import RADBase


class RADTemporal(RADBase):
    STEM = "RAD_TEMPORAL"
    TRACK = "t8"
