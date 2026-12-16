"""Reference (simulated) TurboQuant key quantizer for inner products, after Zandieh, Daliri, Hadian & Mirrokni
(arXiv:2504.19874). Check against the paper's algorithm before relying on exact constants.

Per key k, with b bits per coordinate:
  1. y = Pi k / ||k||, with Pi a random rotation shared by all keys (only its seed is stored, so it costs no bits).
     After rotation each coordinate is approximately N(0, 1/d).
  2. MSE stage: quantize each coordinate of y with a (b-1)-bit Lloyd-Max codebook for N(0, 1/d);
     k_mse = ||k|| Pi^T y_hat.
  3. QJL stage on the residual r = k - k_mse: d sign bits sign(S r) plus ||r||.
Inner products are estimated as <q, k_mse> + QJL(<q, r>), which is unbiased because QJL is.
Storage per key: (b-1) d + d + 2 * 16 bits, plus values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import torch

from .base import Compressor, softmax_lse
from .bits import FP_BITS, generator, quantize_values, value_bits_per_token
from .qjl import qjl_scores


@lru_cache(maxsize=16)
def lloyd_max_gaussian(bits: int, iters: int = 200) -> torch.Tensor:
    """Optimal scalar codebook (2**bits centroids) for a standard normal, by Lloyd's algorithm on a fine grid."""
    grid = torch.linspace(-6, 6, 24001, dtype=torch.float64)
    w = torch.exp(-0.5 * grid**2)
    levels = 2**bits
    c = torch.quantile(
        torch.randn(200000, generator=torch.Generator().manual_seed(0), dtype=torch.float64),
        (torch.arange(levels, dtype=torch.float64) + 0.5) / levels,
    )
    for _ in range(iters):
        assign = (grid[:, None] - c[None, :]).abs().argmin(dim=1)
        num = torch.zeros(levels, dtype=torch.float64).index_add_(0, assign, w * grid)
        den = torch.zeros(levels, dtype=torch.float64).index_add_(0, assign, w)
        c = torch.where(den > 0, num / den.clamp_min(1e-300), c)
    return c


def random_rotation(d: int, seed: int) -> torch.Tensor:
    g = generator(seed, "turboquant-rotation")
    q, r = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    return q * torch.sign(torch.diagonal(r))[None, :]  # Haar-distributed orthogonal matrix


@dataclass
class TurboQuantState:
    K_mse: torch.Tensor  # [n, d] dequantized MSE-stage keys
    S: torch.Tensor  # [d, d] QJL matrix for the residual
    signs: torch.Tensor  # [n, d]
    r_norms: torch.Tensor  # [n]
    V_hat: torch.Tensor
    b: int
    b_v: int
    center: torch.Tensor | None = None  # [d] mean key subtracted before quantizing (stored in fp16)


def mse_quantize(K: torch.Tensor, bits: int, Pi: torch.Tensor) -> torch.Tensor:
    """Stage 1-2: rotate, quantize each coordinate with a Lloyd-Max codebook, rotate back."""
    if bits == 0:
        return torch.zeros_like(K)
    d = K.shape[1]
    norms = K.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    y = (K / norms) @ Pi.T
    codebook = (lloyd_max_gaussian(bits) / math.sqrt(d)).to(K)
    y_hat = codebook[(y[..., None] - codebook).abs().argmin(dim=-1)]
    return norms * (y_hat @ Pi)


class TurboQuant(Compressor):
    """center=True quantizes k - mean(k) (see QJL for why); the mean key is stored once in fp16."""

    name = "turboquant"

    def __init__(self, b_v: int = FP_BITS, seed: int = 0, b: int | None = None, center: bool = False):
        self.b_v, self.seed, self.b, self.center = b_v, seed, b, center

    def configure(self, budget_bits: int, n: int, d: int) -> None:
        budget_bits -= FP_BITS * d if self.center else 0
        per_token = budget_bits // n - 2 * FP_BITS - value_bits_per_token(d, self.b_v)
        if per_token < d:
            raise ValueError(f"budget {budget_bits} too small for TurboQuant at n={n}, d={d}, b_v={self.b_v}")
        self.b = min(
            per_token // d, 9
        )  # beyond ~8 MSE bits the codebook is overkill; leftover budget is unspent

    def fit(self, K, V, Q_calib=None) -> TurboQuantState:
        assert self.b is not None and self.b >= 1, "call configure() or pass b >= 1"
        d = K.shape[1]
        center = K.mean(dim=0) if self.center else None
        K = K - center if self.center else K
        Pi = random_rotation(d, self.seed).to(K)
        K_mse = mse_quantize(K, self.b - 1, Pi)
        R = K - K_mse
        S = torch.randn(d, d, generator=generator(self.seed, "turboquant-qjl")).to(K)
        signs = torch.sign(R @ S.T)
        signs[signs == 0] = 1
        V_hat = quantize_values(V, self.b_v)
        return TurboQuantState(K_mse, S, signs, R.norm(dim=-1), V_hat, self.b, self.b_v, center)

    def scores(self, state: TurboQuantState, Q: torch.Tensor) -> torch.Tensor:
        s = Q @ state.K_mse.T + qjl_scores(Q, state.S, state.signs, state.r_norms)
        return s if state.center is None else s + (Q @ state.center)[:, None]

    def attend_lse(self, state: TurboQuantState, Q: torch.Tensor):
        return softmax_lse(self.scores(state, Q), state.V_hat, self.softcap)

    def bits(self, state: TurboQuantState) -> int:
        n, d = state.K_mse.shape
        center_bits = FP_BITS * d if state.center is not None else 0
        return n * (state.b * d + 2 * FP_BITS + value_bits_per_token(d, state.b_v)) + center_bits
