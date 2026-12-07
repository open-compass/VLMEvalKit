"""T5 Guard-PromptGrid (KG bm_rad_prompt_grid): native VLMEvalKit dataset (new file)."""
from .base import GuardBase


class GuardPromptGrid(GuardBase):
    STEM = "GUARD_PROMPT_GRID"
    TRACK = "t5"
