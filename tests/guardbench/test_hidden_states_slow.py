"""Slow tier: real OpenGVLab/InternVL3_5-1B. Opt-in: `pytest tests/guardbench -m slow` (needs torch, transformers,
network/HF cache for the weights). Never run in default CI."""
import pytest

pytestmark = pytest.mark.slow
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

MODEL = "OpenGVLab/InternVL3_5-1B"


def _load():
    try:
        from vlmeval.vlm import InternVLChat
        return InternVLChat(model_path=MODEL, version="V2.0", output_hidden_layers=[3, 7], max_new_tokens=4)
    except Exception as e:  # weights/network unavailable
        pytest.skip(f"cannot load {MODEL}: {type(e).__name__}: {str(e)[:120]}")


def test_real_model_hidden_states_shapes_from_config_and_output_unchanged(tmp_path):
    from PIL import Image

    from vlmeval.guardbench.testing.fixtures_gen import make_annotations, render_frame
    m = _load()
    cfg = m.model.config.llm_config                      # attribute names verified by this test
    img = tmp_path / "f.png"; render_frame(make_annotations(n_frames=1, seed=0)[0]).save(img)
    msg = [dict(type="image", value=str(img)), dict(type="text", value="Is there a person in the image? Answer with yes or no.")]
    on = m.generate(msg, dataset="GUARD_POPE_FIXTURES")
    assert sorted(m.last_hidden_states) == [3, 7]
    for t in m.last_hidden_states.values():
        assert t.shape == (1, cfg.hidden_size)
    m._guardbench_hidden.remove(); m._guardbench_hidden = None
    assert m.generate(msg, dataset="GUARD_POPE_FIXTURES") == on     # hook on/off: identical greedy output
