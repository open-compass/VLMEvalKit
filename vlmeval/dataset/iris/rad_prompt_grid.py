"""T5 RAD-PromptGrid (KG bm_rad_prompt_grid): native VLMEvalKit dataset (new file; RAD)."""
from .base import RADBase


class RADPromptGrid(RADBase):
    STEM = "RAD_PROMPT_GRID"
    TRACK = "t5"
