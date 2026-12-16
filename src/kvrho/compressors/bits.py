"""Bit accounting and the value quantizer shared by all compressors.

Values are quantized per token with an asymmetric uniform quantizer (min/max stored in fp16),
so every method pays the same price for values at a given b_v.
"""

from __future__ import annotations

import hashlib

import torch

FP_BITS = 16  # fp16/bf16 storage
VALUE_META_BITS = 2 * FP_BITS  # per-token min and max for the value quantizer


def generator(seed: int, salt: str) -> torch.Generator:
    """A CPU generator for one random component of a compressor.

    Salting keeps components (rotation, sketch, ...) independent of each other and of any data generated from
    the same small integer seed (e.g. synthetic test heads built with seed 0).
    """
    mixed = int.from_bytes(hashlib.sha256(f"{salt}:{seed}".encode()).digest()[:8], "little") % 2**63
    return torch.Generator().manual_seed(mixed)


def value_bits_per_token(d: int, b_v: int) -> int:
    if b_v >= FP_BITS:
        return FP_BITS * d
    return b_v * d + VALUE_META_BITS


def quantize_values(V: torch.Tensor, b_v: int) -> torch.Tensor:
    """Per-token asymmetric uniform quantization; returns the dequantized values."""
    if b_v >= FP_BITS:
        return V.clone()
    levels = 2**b_v - 1
    lo = V.min(dim=-1, keepdim=True).values
    hi = V.max(dim=-1, keepdim=True).values
    scale = (hi - lo).clamp_min(1e-12) / levels
    return torch.round((V - lo) / scale) * scale + lo
