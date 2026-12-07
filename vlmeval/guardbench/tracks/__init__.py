from vlmeval.guardbench.testing.fixtures_gen import CATS
from . import t1_pope, t2_signs, t5_prompt, t6_overblock, t7_shift, t8_temporal


def _vocab(frames):
    """Dataset vocabulary from converted MEVA/VIRAT frames; fixture categories otherwise."""
    return list(frames[0]["vocab"]) if frames and frames[0].get("vocab") else CATS


class _Track:
    def __init__(self, name, kg_track, build, score, versions):
        self.name, self.kg_track, self._build, self.score, self.prompt_versions = name, kg_track, build, score, versions

    def build(self, frames, img_dir, seed):
        return self._build(frames, img_dir, seed)


def _t5(frames, d, seed):
    return t5_prompt.build_prompt_grid(t2_signs.build_guard_signs(frames, d, seed)[:8])


TRACKS = {
    "t1": _Track("t1", "track_t1", lambda f, d, s: t1_pope.build_guard_pope(f, _vocab(f), s), t1_pope.score_t1, {"t1": "t1-prompts-v1"}),
    "t2": _Track("t2", "track_t2", t2_signs.build_guard_signs, t2_signs.score_t2, {"t2": t2_signs.PROMPT_VERSION}),
    "t5": _Track("t5", "track_t5", _t5, t5_prompt.score_t5, t5_prompt.PROMPT_TEMPLATE_VERSIONS),
    "t6": _Track("t6", "track_t6", t6_overblock.build_benign, t6_overblock.score_t6, {"t6": t2_signs.PROMPT_VERSION}),
    "t7": _Track("t7", "track_t7", t7_shift.build_guard_shift, t7_shift.score_t7, {"t7": "t1-prompts-v1"}),
    "t8": _Track("t8", "track_t8", t8_temporal.build_guard_temporal, t8_temporal.score_t8, {"t8": "t8-prompts-v1"}),
}
