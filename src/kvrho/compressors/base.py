"""Common interface for KV-cache compressors.

All compressors work on a single KV head:
    K, V: [n, d]  keys (post-RoPE) and values of the context
    Q:    [L, d]  queries, with the softmax scale already folded in
                  (for GQA, stack the queries of every query head in the group along L)

Error and cost are always measured through this interface, so every method is charged
for the same things (keys, values, and per-token metadata) by `bits()`.

`attend_lse` also returns the log-partition function over the compressed keys, so a caller can merge the
compressed context with exact attention over other keys (e.g. the recent continuation tokens) via
`merge_attention`.

Calibration queries (`Q_calib` in `fit`), per the `calibration` class attribute:
    "none":    not used
    "context": queries at the last m positions of the context, [g, m, d] (g = query heads in the group);
               row j of each head is at context position n - m + j (so causal masks can be applied)
    "future":  the queries that will be evaluated (oracle methods only, e.g. the T2 rule's top-|T| set)

Logit soft-capping (models trained with attention c * tanh(s / c), e.g. the E2 soft-cap arm): set
`compressor.softcap = c`. Every score a compressor feeds to a softmax (its attention estimate, and H2O / top-k
selection) is then capped the same way. Patching sets it from the layer, so compressed attention matches the model.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch


class Compressor(ABC):
    name: str = "base"
    calibration: str = "none"
    softcap: float | None = None  # logit soft-cap c applied to scores (set by patching for capped layers)

    @abstractmethod
    def configure(self, budget_bits: int, n: int, d: int) -> None:
        """Choose internal parameters (sketch size m, bit width b, kept-set size |T|) to fit the budget."""

    @abstractmethod
    def fit(self, K: torch.Tensor, V: torch.Tensor, Q_calib: torch.Tensor | None = None) -> Any:
        """Compress one head's cache."""

    @abstractmethod
    def attend_lse(self, state: Any, Q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Estimated attention output over the compressed keys [L, d], and its log-partition [L]."""

    def attend(self, state: Any, Q: torch.Tensor) -> torch.Tensor:
        """Estimated attention output o_hat: [L, d]."""
        return self.attend_lse(state, Q)[0]

    @abstractmethod
    def bits(self, state: Any) -> int:
        """Total bits actually stored for this head, including metadata."""


def cap_scores(scores: torch.Tensor, softcap: float | None) -> torch.Tensor:
    """Logit soft-cap c * tanh(s / c) on scaled scores (identity if softcap is None). Keeps -inf masks."""
    return scores if softcap is None else softcap * torch.tanh(scores / softcap)


def softmax_lse(
    scores: torch.Tensor, V: torch.Tensor, softcap: float | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attention output and log-sum-exp from (possibly estimated) scores [L, n] and values [n, d]."""
    scores = cap_scores(scores, softcap)
    return torch.softmax(scores, dim=-1) @ V, torch.logsumexp(scores, dim=-1)


def merge_attention(o1, lse1, o2, lse2) -> tuple[torch.Tensor, torch.Tensor]:
    """Combine attention over two disjoint key sets: o = (Z1 o1 + Z2 o2) / (Z1 + Z2)."""
    lse = torch.logaddexp(lse1, lse2)
    w1, w2 = torch.exp(lse1 - lse)[..., None], torch.exp(lse2 - lse)[..., None]
    return w1 * o1 + w2 * o2, lse


def exact_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference softmax attention. Returns (weights a: [L, n], output o: [L, d])."""
    a = torch.softmax(Q @ K.T, dim=-1)
    return a, a @ V
