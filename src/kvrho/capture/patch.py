"""Patch mode: replace one (layer, KV head) with a compressor, under the prefill-then-continuation protocol.

Tokens [0, n_ctx) are the context, whose cache is compressed; tokens [n_ctx, L) are the continuation. Each
continuation query attends to the compressed context plus the exact continuation keys up to itself, merged
through log-sum-exp. Context positions keep their exact outputs (they were computed before compression).
Soft-capped layers apply the same cap to every score, compressed or exact.
One KV head serves every query head in its GQA group, so all of the group's outputs are replaced.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ..compressors.base import Compressor, cap_scores, merge_attention


@dataclass
class PatchSpec:
    layer: int
    kv_head: int
    compressor: Compressor
    n_ctx: int
    calib_len: int = 256  # context queries handed to "context"-calibrated methods (H2O)
    calib_queries: torch.Tensor | None = (
        None  # [r, m, D] scaled context queries (needed in continuation mode)
    )
    stats: dict = field(default_factory=dict)  # filled in: bits stored, relative attention-output error


def patched_output(
    spec: PatchSpec, query, key, value, out, scale: float, softcap: float | None = None
) -> torch.Tensor:
    """Replace one KV head's group of outputs at the continuation positions. Two modes:

    full:          query [1, H, L, D] covers the whole sequence (one forward over all tokens)
    continuation:  query [1, H, L - n_ctx, D] covers only the continuation, with the context coming from a KV cache
    key/value are [1, H_kv, L, D] (post-RoPE) in both; out is [1, Lq, H, D].
    softcap: the layer's logit soft-cap c (attention uses c * tanh(s / c)); applied to the compressed and the exact
    part, and handed to the compressor (its attention estimate and any attention-based token selection).
    """
    if query.shape[0] != 1:
        raise ValueError("patching supports batch size 1")
    H, Lq, _ = query.shape[1:]
    L, n = key.shape[2], spec.n_ctx
    if not 0 < n < L:
        raise ValueError(f"n_ctx={n} must be inside the sequence (length {L})")
    if Lq == L:
        first_cont = n  # row of the first continuation query in `query` / `out`
    elif Lq == L - n:
        first_cont = 0
    else:
        raise ValueError(
            f"query length {Lq} matches neither the full sequence ({L}) nor the continuation ({L - n})"
        )
    r = H // key.shape[1]
    heads = slice(spec.kv_head * r, (spec.kv_head + 1) * r)

    q = query[0, heads].float() * scale  # [r, Lq, D]
    qc = q[:, first_cont:]  # [r, Lc, D] continuation queries
    K, V = key[0, spec.kv_head].float(), value[0, spec.kv_head].float()  # [L, D]
    comp = spec.compressor
    comp.softcap = softcap
    calib = None
    if comp.calibration == "future":
        calib = qc
    elif comp.calibration == "context":
        calib = spec.calib_queries
        if calib is None:
            if first_cont == 0:
                raise ValueError("continuation mode needs spec.calib_queries for context-calibrated methods")
            calib = q[:, max(0, n - spec.calib_len) : n]
        calib = calib.to(q)

    state = comp.fit(K[:n], V[:n], calib)
    spec.stats["bits"] = comp.bits(state)

    o1, lse1 = comp.attend_lse(state, qc.reshape(-1, qc.shape[-1]))
    o1, lse1 = o1.view(*qc.shape), lse1.view(*qc.shape[:2])

    Lc = L - n
    s2 = cap_scores(qc @ K[n:].T, softcap)  # [r, Lc, Lc]: exact attention among continuation tokens, causal
    s2 = s2.masked_fill(torch.ones(Lc, Lc, dtype=torch.bool, device=s2.device).triu(1), float("-inf"))
    o2, lse2 = torch.softmax(s2, dim=-1) @ V[n:], torch.logsumexp(s2, dim=-1)

    o, _ = merge_attention(o1, lse1, o2, lse2)  # [r, Lc, D]
    exact = out[0, first_cont:, heads].transpose(0, 1).float()  # [r, Lc, D]
    err2 = (o - exact).pow(2).sum(-1)
    spec.stats["op_err_rel"] = (err2.mean() / exact.pow(2).sum(-1).mean().clamp_min(1e-30)).sqrt().item()
    new = out.clone()
    new[0, first_cont:, heads] = o.transpose(0, 1).to(out.dtype)
    return new
