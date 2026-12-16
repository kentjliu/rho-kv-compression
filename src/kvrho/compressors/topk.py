"""Subset methods: keep |T| tokens (keys at b_k bits, values at b_v bits) and drop the rest.

Attention over the kept set is renormalized, which is how eviction behaves in practice. Post-RoPE keys carry
their position, so no index bits are charged.

    TopKOracle: T = top-|T| keys by mean attention of the queries being evaluated (the T2 rule's T).
    H2O:        attention sinks + a recent window + heavy hitters by accumulated (causal) attention of the
                context's own queries (Zhang et al. 2023; sinks from Xiao et al. 2024).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .base import Compressor, cap_scores, softmax_lse
from .bits import FP_BITS, quantize_values, value_bits_per_token


@dataclass
class SubsetState:
    idx: torch.Tensor  # [|T|]
    K: torch.Tensor  # [|T|, d]
    V: torch.Tensor  # [|T|, d]
    b_k: int
    b_v: int


def subset_bits(t: int, d: int, b_k: int, b_v: int) -> int:
    return t * (b_k * d + value_bits_per_token(d, b_v))


class SubsetCompressor(Compressor):
    def __init__(self, b_k: int = FP_BITS, b_v: int = FP_BITS, t: int | None = None):
        if b_k < FP_BITS:
            raise NotImplementedError("subset methods store kept keys exactly for now (b_k=16)")
        self.b_k, self.b_v, self.t = b_k, b_v, t

    def configure(self, budget_bits: int, n: int, d: int) -> None:
        self.t = max(1, min(n, budget_bits // subset_bits(1, d, self.b_k, self.b_v)))

    def select(self, K: torch.Tensor, V: torch.Tensor, Q_calib: torch.Tensor | None) -> torch.Tensor:
        """Indices of the kept tokens (exactly self.t of them, or all if t >= n)."""
        raise NotImplementedError

    def fit(self, K, V, Q_calib=None) -> SubsetState:
        assert self.t is not None, "call configure() or pass t"
        idx = self.select(K, V, Q_calib).sort().values
        return SubsetState(idx, K[idx], quantize_values(V[idx], self.b_v), self.b_k, self.b_v)

    def attend_lse(self, state: SubsetState, Q: torch.Tensor):
        return softmax_lse(Q @ state.K.T, state.V, self.softcap)

    def bits(self, state: SubsetState) -> int:
        t, d = state.K.shape
        return subset_bits(t, d, state.b_k, state.b_v)


class TopKOracle(SubsetCompressor):
    name = "topk_oracle"
    calibration = "future"

    def select(self, K, V, Q_calib):
        assert Q_calib is not None, "TopKOracle needs the evaluated queries as Q_calib"
        Q = Q_calib.reshape(-1, K.shape[1])
        return torch.softmax(cap_scores(Q @ K.T, self.softcap), dim=-1).mean(dim=0).topk(self.t).indices


class H2O(SubsetCompressor):
    """Sinks + recent window + heavy hitters. `recent_frac` of the non-sink budget goes to the recent window."""

    name = "h2o"
    calibration = "context"

    def __init__(self, n_sink: int = 4, recent_frac: float = 0.5, **kw):
        super().__init__(**kw)
        self.n_sink, self.recent_frac = n_sink, recent_frac

    def select(self, K, V, Q_calib):
        n, t = K.shape[0], self.t
        if t >= n:
            return torch.arange(n, device=K.device)
        n_sink = min(self.n_sink, t)
        n_recent = min(int(self.recent_frac * (t - n_sink)), n - n_sink)
        keep = torch.zeros(n, dtype=torch.bool, device=K.device)
        keep[:n_sink] = True
        if n_recent:
            keep[n - n_recent :] = True
        n_heavy = t - int(keep.sum())
        if n_heavy > 0:
            score = self.accumulated_attention(K, Q_calib, self.softcap).masked_fill(keep, float("-inf"))
            keep[score.topk(n_heavy).indices] = True
        return keep.nonzero().squeeze(-1)

    @staticmethod
    def accumulated_attention(
        K: torch.Tensor, Q_calib: torch.Tensor, softcap: float | None = None
    ) -> torch.Tensor:
        """Sum over context queries of their causal attention to each key: [n]."""
        assert Q_calib is not None and Q_calib.dim() == 3, "H2O needs context queries [g, m, d]"
        n, m = K.shape[0], Q_calib.shape[1]
        pos = torch.arange(n - m, n, device=K.device)  # positions of the calibration queries
        mask = torch.arange(n, device=K.device)[None, :] > pos[:, None]  # [m, n], True = future key
        s = cap_scores(Q_calib @ K.T, softcap).masked_fill(mask, float("-inf"))  # [g, m, n]
        return torch.softmax(s, dim=-1).sum(dim=(0, 1))
