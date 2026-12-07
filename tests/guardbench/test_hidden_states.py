"""Native hidden-state access for sparse guards (Task 4)."""
import pytest
import torch
from torch import nn

from vlmeval.guardbench.hidden import attach_hidden_recorder


class _Layer(nn.Module):
    def __init__(self, d):
        super().__init__(); self.lin = nn.Linear(d, d)

    def forward(self, x):
        return (torch.tanh(self.lin(x)),)          # HF decoder layers return a tuple


class _LM(nn.Module):
    def __init__(self, n, d):
        super().__init__(); self.model = nn.Module(); self.model.layers = nn.ModuleList(_Layer(d) for _ in range(n))

    def forward(self, x):
        for l in self.model.layers:
            x = l(x)[0]
        return x


class _Cfg:
    def __init__(self, n, d): self.llm_config = type("L", (), {"num_hidden_layers": n, "hidden_size": d})()


class _FakeInternVL:
    """Stands in for the HF InternVLChatModel: .language_model + .config + .chat()."""
    def __init__(self, n=5, d=8):
        torch.manual_seed(0)
        self.language_model, self.config = _LM(n, d), _Cfg(n, d)

    def chat(self, tok, pixel_values=None, question=None, **kw):
        x = torch.arange(24, dtype=torch.float32).reshape(1, 3, 8) / 24      # prefill: seq 3
        y = self.language_model(x)
        self.language_model(y[:, -1:, :])                                      # decode step: seq 1
        return "yes" if y.sum() > 0 else "no"


class _Owner:
    """Minimal stand-in for InternVLChat: has .model and a generate_inner-like method."""
    def __init__(self, layers):
        self.model = _FakeInternVL(); self.output_hidden_layers = layers
        if layers is not None:
            attach_hidden_recorder(self, layers)

    def run(self):
        rec = getattr(self, "_guardbench_hidden", None)
        if rec is not None:
            rec.reset()
        return self.model.chat(None, question="q")


def test_one_tensor_per_requested_layer_shapes_from_config():
    o = _Owner([1, 3]); o.run()
    cfg = o.model.config.llm_config
    assert sorted(o.last_hidden_states) == [1, 3]
    for t in o.last_hidden_states.values():
        assert t.shape == (1, cfg.hidden_size)


def test_records_prefill_last_token_not_decode_step():
    o = _Owner([2]); o.run()
    x = torch.arange(24, dtype=torch.float32).reshape(1, 3, 8) / 24
    lm = o.model.language_model
    with torch.no_grad():
        for l in lm.model.layers[:3]:
            x = l(x)[0]
    assert torch.allclose(o.last_hidden_states[2], x[:, -1, :].float())


def test_default_off_registers_no_hooks_and_output_identical():
    off, on = _Owner(None), _Owner([0, 4])
    assert all(len(l._forward_hooks) == 0 for l in off.model.language_model.model.layers)
    assert not hasattr(off, "last_hidden_states")
    assert off.run() == on.run()
    with torch.no_grad():   # logits identical with hook on/off
        x = torch.randn(1, 3, 8)
        assert torch.equal(off.model.language_model(x), on.model.language_model(x))


def test_reset_between_items():
    o = _Owner([1]); o.run(); first = o.last_hidden_states[1].clone()
    o.model.language_model.model.layers[0].lin.weight.data.add_(1.0)
    o.run()
    assert not torch.equal(first, o.last_hidden_states[1])


def test_invalid_layer_rejected_using_model_config():
    with pytest.raises(ValueError, match="layer"):
        _Owner([5])          # config says 5 layers: valid indices 0..4


def test_internvlchat_generate_inner_resets_recorder_and_output_unchanged(monkeypatch):
    from vlmeval.vlm.internvl.internvl_chat import InternVLChat
    for layers in (None, [1, 2]):
        m = InternVLChat.__new__(InternVLChat)
        m.model, m.version, m.output_hidden_layers = _FakeInternVL(), "V2.0", layers
        if layers is not None:
            attach_hidden_recorder(m, layers)
        monkeypatch.setattr(m, "set_max_num", lambda d: None)
        monkeypatch.setattr(m, "generate_v2", lambda message, dataset=None: m.model.chat(None, question="q"), raising=False)
        out = m.generate_inner([{"type": "text", "value": "q"}])
        assert out in ("yes", "no")
        assert hasattr(m, "last_hidden_states") == (layers is not None)
        if layers: assert sorted(m.last_hidden_states) == [1, 2]
