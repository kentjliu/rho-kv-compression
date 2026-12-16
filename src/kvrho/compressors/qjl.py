"""Reference (simulated) QJL key quantizer, after Zandieh, Daliri & Han (AAAI 2025).

Per key: m sign bits sign(S k) from a Gaussian S in R^{m x d} shared by all keys, plus ||k|| in fp16.
Score estimate:  s_hat = sqrt(pi/2) / m * ||k|| * <S q, sign(S k)>,
which is unbiased with Var = (pi/2 * ||q||^2 ||k||^2 - <q,k>^2) / m.

This is plain PyTorch for measurement, not a fast kernel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .base import Compressor, softmax_lse
from .bits import FP_BITS, generator, quantize_values, value_bits_per_token


@dataclass
class QJLState:
    S: torch.Tensor  # [m, d]
    signs: torch.Tensor  # [n, m], entries +-1
    norms: torch.Tensor  # [n]
    V_hat: torch.Tensor  # [n, d]
    b_v: int
    center: torch.Tensor | None = None  # [d] mean key subtracted before sketching (stored in fp16)


def qjl_scores(Q: torch.Tensor, S: torch.Tensor, signs: torch.Tensor, norms: torch.Tensor) -> torch.Tensor:
    """Estimated scores <q_l, k_i>: [L, n]."""
    m = S.shape[0]
    return math.sqrt(math.pi / 2) / m * (Q @ S.T) @ signs.T * norms[None, :]


class QJL(Compressor):
    """center=True sketches k - mean(k) instead of k. Softmax ignores a shift shared by all keys, so this costs
    one stored vector but removes a large common key component (which otherwise dominates ||k|| and the noise)."""

    name = "qjl"

    def __init__(self, b_v: int = 16, seed: int = 0, m: int | None = None, center: bool = False):
        self.b_v = b_v
        self.seed = seed
        self.m = m
        self.center = center

    def configure(self, budget_bits: int, n: int, d: int) -> None:
        budget_bits -= FP_BITS * d if self.center else 0
        per_token = budget_bits // n - FP_BITS - value_bits_per_token(d, self.b_v)
        if per_token < 1:
            raise ValueError(f"budget {budget_bits} too small for QJL at n={n}, d={d}, b_v={self.b_v}")
        self.m = per_token

    def fit(self, K, V, Q_calib=None) -> QJLState:
        assert self.m is not None, "call configure() or pass m"
        center = K.mean(dim=0) if self.center else None
        Kc = K - center if self.center else K
        S = torch.randn(self.m, K.shape[1], generator=generator(self.seed, "qjl")).to(K)
        signs = torch.sign(Kc @ S.T)
        signs[signs == 0] = 1
        return QJLState(S, signs, Kc.norm(dim=-1), quantize_values(V, self.b_v), self.b_v, center)

    def scores(self, state: QJLState, Q: torch.Tensor) -> torch.Tensor:
        s = qjl_scores(Q, state.S, state.signs, state.norms)
        return s if state.center is None else s + (Q @ state.center)[:, None]

    def attend_lse(self, state: QJLState, Q: torch.Tensor):
        return softmax_lse(self.scores(state, Q), state.V_hat, self.softcap)

    def bits(self, state: QJLState) -> int:
        n, m = state.signs.shape
        d = state.V_hat.shape[1]
        center_bits = FP_BITS * d if state.center is not None else 0
        return n * (m + FP_BITS + value_bits_per_token(d, state.b_v)) + center_bits
