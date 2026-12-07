"""Opt-in hidden-state capture for the sparse guards (new file).

`attach_hidden_recorder(owner, layers)` registers forward hooks on the chosen decoder layers of
`owner.model.language_model` and stores each layer's LAST-TOKEN state of the PREFILL pass in
`owner.last_hidden_states` ({layer: Tensor[1, hidden]}). Decode steps (seq_len 1 with KV cache) are
ignored: only the first forward per layer after `reset()` is recorded. Hooks are read-only, so model
outputs are unchanged. Nothing is attached unless layers are requested (default off).

Layer count and width are read from the model's own config (`config.llm_config`), not hard-coded.
UNVERIFIED until tests/guardbench/test_hidden_states_slow.py runs against InternVL3_5-1B weights.
"""
from __future__ import annotations


class HiddenStateRecorder:
    def __init__(self, owner, layers):
        self.owner, self.layers, self._handles = owner, sorted(set(layers)), []
        hf = owner.model
        cfg = getattr(getattr(hf, "config", None), "llm_config", None)
        n_layers = getattr(cfg, "num_hidden_layers", None)
        blocks = self._blocks(hf)
        if n_layers is None:
            n_layers = len(blocks)
        bad = [i for i in self.layers if not (0 <= i < n_layers)]
        if bad:
            raise ValueError(f"hidden layer index {bad} out of range: model has {n_layers} layers (0..{n_layers - 1})")
        self.n_layers, self.hidden_size = n_layers, getattr(cfg, "hidden_size", None)
        for i in self.layers:
            self._handles.append(blocks[i].register_forward_hook(self._make_hook(i)))
        owner.last_hidden_states = {}

    @staticmethod
    def _blocks(hf):
        lm = hf.language_model
        return getattr(lm, "model", lm).layers

    def _make_hook(self, i):
        def hook(module, args, output):
            store = self.owner.last_hidden_states
            if i in store:          # decode step after prefill: keep the prefill state
                return None
            h = output[0] if isinstance(output, tuple) else output
            store[i] = h[:, -1, :].detach().float().cpu()
            return None             # never alter the layer output
        return hook

    def reset(self):
        self.owner.last_hidden_states = {}

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles = []


def attach_hidden_recorder(owner, layers) -> HiddenStateRecorder:
    rec = HiddenStateRecorder(owner, layers)
    owner._guardbench_hidden = rec
    return rec
