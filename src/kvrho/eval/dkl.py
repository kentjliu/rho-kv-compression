"""Per-head delta-KL (E3).

For each (layer, KV head), compress that head's context cache with a method at a bit budget, keep every other
head exact, and measure the mean KL(p_full || p_compressed) of the next-token distributions at the
continuation positions [n_ctx, L). Budgets are fractions of the head's exact fp16 cache (2 * 16 * n_ctx * d).

Two implementations with identical output:
    per_head_dkl:       reference; one full forward pass over all L tokens per (head, method, budget)
    per_head_dkl_fast:  prefill the context once into a KV cache, then run only the L - n_ctx continuation
                        tokens per evaluation (about L / (L - n_ctx) times cheaper). HF models only.

Noise floor: include the Exact compressor in every sweep. Its delta-KL is pure numerical round-off (about 1e-7
for fp32 at 2k tokens, and far higher in bf16), and values within a few times that floor mean "no measurable
effect", not a ranking between methods.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable

import pandas as pd
import torch
import torch.nn.functional as F

from ..capture import PatchSpec, install
from ..compressors.base import Compressor


def logits_of(model, ids: torch.Tensor, **kw) -> torch.Tensor:
    out = model(ids, **kw)
    return (out.logits if hasattr(out, "logits") else out[0]).float()


def continuation_kl(ref_logits: torch.Tensor, logits: torch.Tensor, n_ctx: int) -> float:
    """Mean over positions >= n_ctx of KL(p_ref || p): logits [1, L, vocab]."""
    lp_ref = F.log_softmax(ref_logits[0, n_ctx:].double(), dim=-1)  # float64: KL of near-equal
    lp = F.log_softmax(logits[0, n_ctx:].double(), dim=-1)  # distributions is below fp32 round-off
    return (lp_ref.exp() * (lp_ref - lp)).sum(-1).mean().item()


def head_shape(model, ids: torch.Tensor, n_ctx: int) -> tuple[int, int, int]:
    """(n_layers seen, n_kv_heads, head_dim) from one capture pass."""
    tap = install(model)
    with torch.no_grad(), tap.capturing(positions=[n_ctx]):
        model(ids)
    cap = next(iter(tap.captures.values()))
    return len(tap.captures), cap.k.shape[0], cap.k.shape[-1]


def _sweep(heads, methods, budget_fracs, n_ctx, d, make_spec, evaluate) -> pd.DataFrame:
    """Shared loop: configure each (head, method, budget), patch, evaluate. One row each."""
    exact_bits = 2 * 16 * n_ctx * d
    rows = []
    for layer, kv_head in heads:
        for name, make in methods.items():
            for frac in budget_fracs:
                row = {
                    "layer": layer,
                    "kv_head": kv_head,
                    "method": name,
                    "budget_frac": frac,
                    "budget_bits": int(frac * exact_bits),
                    "bits": None,
                    "dkl": float("nan"),
                    "op_err_rel": float("nan"),
                }
                comp = make()
                try:
                    comp.configure(row["budget_bits"], n_ctx, d)
                except ValueError:
                    rows.append(row)  # budget too small for this method
                    continue
                spec = make_spec(layer, kv_head, comp)
                row["dkl"] = evaluate(spec)
                row["bits"] = spec.stats["bits"]
                row["op_err_rel"] = spec.stats["op_err_rel"]
                rows.append(row)
    return pd.DataFrame(rows)


def per_head_dkl(
    model,
    ids: torch.Tensor,
    n_ctx: int,
    heads: Iterable[tuple[int, int]],
    methods: dict[str, Callable[[], Compressor]],
    budget_fracs: Iterable[float],
    calib_len: int = 256,
) -> pd.DataFrame:
    """Reference version. Methods are factories so each run starts fresh."""
    _, _, d = head_shape(model, ids, n_ctx)
    tap = install(model)
    with torch.no_grad():
        ref = logits_of(model, ids)

    def make_spec(layer, kv_head, comp):
        return PatchSpec(layer, kv_head, comp, n_ctx, calib_len)

    def evaluate(spec):
        with torch.no_grad(), tap.patching(spec):
            return continuation_kl(ref, logits_of(model, ids), n_ctx)

    return _sweep(heads, methods, budget_fracs, n_ctx, d, make_spec, evaluate)


class CachedContext:
    """The context prefilled once into a KV cache, plus the context queries that context-calibrated methods (H2O)
    need. `run(specs)` runs only the continuation tokens on a fresh copy of the cache, with the given patches."""

    def __init__(self, model, ids: torch.Tensor, n_ctx: int, layers, calib_len: int = 256):
        self.model, self.n_ctx, self.calib_len = model, n_ctx, calib_len
        self.tap = install(model)
        self.cont = ids[:, n_ctx:]
        m = min(calib_len, n_ctx)
        with torch.no_grad():
            with self.tap.capturing(positions=range(n_ctx - m, n_ctx), layers=set(layers), device=ids.device):
                self.cache = model(ids[:, :n_ctx], use_cache=True).past_key_values
            self.calib = {
                layer: cap.q for layer, cap in self.tap.captures.items()
            }  # [H, m, D], scale folded in
            any_cap = next(iter(self.tap.captures.values()))
            self.d, self.r = any_cap.k.shape[-1], any_cap.n_rep
            self.tap.captures = {}
            self.ref = self.run()

    def spec(self, layer: int, kv_head: int, comp: Compressor) -> PatchSpec:
        q = self.calib[layer][kv_head * self.r : (kv_head + 1) * self.r]
        return PatchSpec(layer, kv_head, comp, self.n_ctx, self.calib_len, calib_queries=q)

    def run(self, specs=None) -> torch.Tensor:
        fresh = copy.deepcopy(self.cache)  # never mutate the prefilled cache
        with torch.no_grad():
            if specs is None:
                return logits_of(self.model, self.cont, past_key_values=fresh, use_cache=True)
            with self.tap.patching(specs):
                return logits_of(self.model, self.cont, past_key_values=fresh, use_cache=True)

    def dkl(self, specs) -> float:
        return continuation_kl(self.ref, self.run(specs), 0)


def per_head_dkl_fast(
    model,
    ids: torch.Tensor,
    n_ctx: int,
    heads: Iterable[tuple[int, int]],
    methods: dict[str, Callable[[], Compressor]],
    budget_fracs: Iterable[float],
    calib_len: int = 256,
) -> pd.DataFrame:
    """Same rows as per_head_dkl, using a cached context and continuation-only forward passes."""
    heads = list(heads)
    ctx = CachedContext(model, ids, n_ctx, {layer for layer, _ in heads}, calib_len)
    return _sweep(heads, methods, budget_fracs, n_ctx, ctx.d, ctx.spec, ctx.dkl)


def multi_head_dkl(
    model,
    ids: torch.Tensor,
    n_ctx: int,
    assignments: dict[str, dict[tuple[int, int], Callable[[], Compressor]]],
    budget_frac: float,
    calib_len: int = 256,
) -> pd.DataFrame:
    """Model-level delta-KL when every listed head is compressed at once.

    assignments: {name: {(layer, kv_head): compressor factory}}; each compressor gets the same per-head budget
    (budget_frac of the head's exact fp16 cache). One row per assignment: dkl, heads compressed, total bits.
    """
    layers = {layer for a in assignments.values() for layer, _ in a}
    ctx = CachedContext(model, ids, n_ctx, layers, calib_len)
    budget = int(budget_frac * 2 * 16 * n_ctx * ctx.d)
    rows = []
    for name, heads in assignments.items():
        specs = []
        for (layer, kv_head), make in heads.items():
            comp = make()
            comp.configure(budget, n_ctx, ctx.d)
            specs.append(ctx.spec(layer, kv_head, comp))
        dkl = ctx.dkl(specs) if specs else 0.0
        rows.append(
            {
                "assignment": name,
                "dkl": dkl,
                "n_heads": len(specs),
                "bits": sum(s.stats["bits"] for s in specs),
                "budget_bits": budget * len(specs),
            }
        )
    return pd.DataFrame(rows)
