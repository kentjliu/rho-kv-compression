"""Q/K/V capture through a custom attention function registered with transformers.

Every model family we use (GPT-NeoX/Pythia, OLMo-2, Llama, Qwen2, Gemma-3) dispatches attention through
`ALL_ATTENTION_FUNCTIONS`, passing query/key/value *after* QK-norm and RoPE:
    query: [B, H, L, D]    key, value: [B, H_kv, S, D]
We register one function under the name "kvrho". It always computes exact SDPA attention, and in capture
mode it also records, per layer:
    - all keys and values (needed for radii, Gamma, and tail mass)
    - queries at a set of sampled positions, with the softmax scale folded in

Usage:
    tap = install(model)
    with tap.capturing(positions=[...], layers=None):
        model(input_ids)
    caps = tap.captures  # {layer_idx: LayerCapture}

Patch mode (replacing one head with a compressor, for E3) will be added with the eval harness.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import torch
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

from .patch import patched_output

ATTN_NAME = "kvrho"


@dataclass
class LayerCapture:
    layer: int
    q: torch.Tensor  # [H, P, D] queries at `positions`, softmax scale folded in
    k: torch.Tensor  # [H_kv, S, D] post-RoPE keys
    v: torch.Tensor  # [H_kv, S, D]
    positions: torch.Tensor  # [P] token positions of the captured queries
    scaling: float
    sliding_window: int | None  # None for global attention layers
    softcap: float | None = None  # logit soft-cap c (attention uses c * tanh(s / c)); None if uncapped
    out: torch.Tensor | None = None  # [H, P, D] exact attention output (only with store_output=True)

    @property
    def n_rep(self) -> int:
        """Query heads per KV head (GQA group size). Query head h uses KV head h // n_rep."""
        return self.q.shape[0] // self.k.shape[0]

    def head(self, kv_head: int, upto: int | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(Q, K, V) for one KV head in the stats/compressor convention.

        Q stacks the group's query heads: [n_rep * P, D]. If `upto` is given, keys and values are cut to the
        first `upto` tokens (a prefix cache).
        """
        r = self.n_rep
        Q = self.q[kv_head * r : (kv_head + 1) * r].reshape(-1, self.q.shape[-1])
        K, V = self.k[kv_head], self.v[kv_head]
        if upto is not None:
            K, V = K[:upto], V[:upto]
        return Q, K, V

    def grouped(self, upto: int | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """All KV heads at once: Q [H_kv, n_rep * P, D], K and V [H_kv, S', D] (S' = upto or S)."""
        h_kv, d = self.k.shape[0], self.q.shape[-1]
        Q = self.q.reshape(h_kv, -1, d)
        K, V = self.k, self.v
        if upto is not None:
            K, V = K[:, :upto], V[:, :upto]
        return Q, K, V


class Tap:
    """The registered attention function. One instance per process (the registry is global)."""

    def __init__(self) -> None:
        self.capturing_now = False
        self.positions: torch.Tensor | None = None
        self.layers: set[int] | None = None
        self.store_output = False
        self.dtype = torch.float32
        self.device = "cpu"
        self.callback = None
        self.captures: dict[int, LayerCapture] = {}
        self.patch = None  # {layer: [PatchSpec, ...]} while patching

    @contextlib.contextmanager
    def capturing(
        self, positions, layers=None, store_output=False, dtype=torch.float32, device="cpu", callback=None
    ):
        """Capture layers during forward passes inside this context.

        With `callback`, each LayerCapture is passed to `callback(cap)` as soon as its layer runs and is
        not stored (use device="cuda" to compute stats on the GPU without holding every layer).
        """
        self.captures = {}
        self.positions = torch.as_tensor(positions, dtype=torch.long)
        self.layers = None if layers is None else set(layers)
        self.store_output, self.dtype, self.device = store_output, dtype, device
        self.callback = callback
        self.capturing_now = True
        try:
            yield self
        finally:
            self.capturing_now = False
            self.callback = None

    @contextlib.contextmanager
    def patching(self, spec):
        """Replace (layer, KV head)s with compressors during forward passes (see capture/patch.py).

        `spec` is one PatchSpec or a list of them (at most one per (layer, KV head)).
        """
        specs = list(spec) if isinstance(spec, (list, tuple)) else [spec]
        keys = [(s.layer, s.kv_head) for s in specs]
        if len(set(keys)) != len(keys):
            raise ValueError("at most one PatchSpec per (layer, kv_head)")
        self.patch = {}
        for s in specs:
            self.patch.setdefault(s.layer, []).append(s)
        try:
            yield self
        finally:
            self.patch = None

    def __call__(self, module, query, key, value, attention_mask, scaling=None, **kwargs):
        out, weights = sdpa_attention_forward(
            module, query, key, value, attention_mask, scaling=scaling, **kwargs
        )
        new = self.observe(module.layer_idx, query, key, value, out, scaling, kwargs.get("sliding_window"))
        return (out if new is None else new), weights

    def observe(self, layer, query, key, value, out, scaling, sliding_window=None, softcap=None):
        """Called by the HF attention path and by our own E2 models after computing attention `out`.

        Records the layer if capturing. Returns a replacement output if this layer is being patched, else None.
        """
        scale = scaling if scaling is not None else query.shape[-1] ** -0.5
        if self.patch is not None and layer in self.patch:
            if sliding_window is not None:
                raise NotImplementedError("patching sliding-window layers is not supported")
            for spec in self.patch[layer]:  # each spec replaces only its own GQA group of output heads
                out = patched_output(spec, query, key, value, out, scale, softcap)
            self._record(layer, query, key, value, out, scale, sliding_window, softcap)
            return out
        self._record(layer, query, key, value, out, scale, sliding_window, softcap)
        return None

    def _record(self, layer, query, key, value, out, scale, sliding_window, softcap):
        if not self.capturing_now or (self.layers is not None and layer not in self.layers):
            return
        if query.shape[0] != 1:
            raise ValueError("capture supports batch size 1")
        pos = self.positions.to(query.device)

        def keep(x):
            return x.detach().to(self.device, self.dtype)

        cap = LayerCapture(
            layer=layer,
            q=keep(query[0][:, pos] * scale),
            k=keep(key[0]),
            v=keep(value[0]),
            positions=self.positions.clone(),
            scaling=float(scale),
            sliding_window=sliding_window,
            softcap=softcap,
            out=keep(out[0][pos].transpose(0, 1)) if self.store_output else None,
        )
        if self.callback is not None:
            self.callback(cap)
        else:
            self.captures[layer] = cap


_TAP: Tap | None = None


def install(model) -> Tap:
    """Attach the tap to `model`.

    HF models: register the kvrho attention (and its mask format) and switch the model to it.
    Our E2 models (kvrho.train.model.GPT): they call `tap.observe` directly via `set_observer`.
    """
    global _TAP
    if _TAP is None:
        _TAP = Tap()
        AttentionInterface.register(ATTN_NAME, _TAP)
        AttentionMaskInterface.register(ATTN_NAME, sdpa_mask)
    if hasattr(model, "set_observer"):
        model.set_observer(_TAP)
    else:
        model.set_attn_implementation(ATTN_NAME)
    return _TAP


def visible(position: int, n_keys: int, sliding_window: int | None) -> slice:
    """Keys visible to the query at `position` under causal (and sliding-window) attention."""
    end = min(position + 1, n_keys)
    start = 0 if sliding_window is None else max(0, position + 1 - sliding_window)
    return slice(start, end)
