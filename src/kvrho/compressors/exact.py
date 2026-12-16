from __future__ import annotations

from dataclasses import dataclass

import torch

from .base import Compressor, softmax_lse
from .bits import FP_BITS


@dataclass
class ExactState:
    K: torch.Tensor
    V: torch.Tensor


class Exact(Compressor):
    """Uncompressed fp16 cache. Sanity baseline: delta-KL must be 0."""

    name = "exact"

    def configure(self, budget_bits: int, n: int, d: int) -> None:
        pass

    def fit(self, K, V, Q_calib=None) -> ExactState:
        return ExactState(K, V)

    def attend_lse(self, state: ExactState, Q: torch.Tensor):
        return softmax_lse(Q @ state.K.T, state.V, self.softcap)

    def bits(self, state: ExactState) -> int:
        n, d = state.K.shape
        return 2 * FP_BITS * n * d
