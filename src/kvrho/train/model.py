"""E2 model: a nanoGPT-style decoder with Llama-style blocks (RoPE, RMSNorm, SwiGLU, tied embeddings).

The three E2 arms differ only in config:
    baseline:   qk_norm="none",     softcap=None
    QK-norm:    qk_norm="per_head", softcap=None     (RMSNorm with learned gain on each head's q and k)
    fixed QK-norm: qk_norm="per_head_fixed"          (RMSNorm without gain: ||q|| = ||k|| = sqrt(d), so the scaled
                                                      raw rho is at most sqrt(d) for the whole of training)
    soft-cap:   qk_norm="none",     softcap=c        (attention uses c * tanh(s / c) on scaled logits s)
All arms use FlexAttention, so the attention kernel is the same across arms.

For the E1 census, `set_observer(tap)` makes every layer report its post-norm, post-RoPE q/k/v to the tap
(see kvrho.capture.install).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

warnings.filterwarnings("ignore", message="flex_attention called without torch.compile")


@dataclass
class GPTConfig:
    vocab_size: int = 50304  # GPT-2's 50257, padded to a multiple of 64
    seq_len: int = 2048
    n_layer: int = 12
    n_head: int = 12
    d_model: int = 768
    mlp_hidden: int | None = None  # default: 8/3 * d_model rounded up to a multiple of 64
    qk_norm: str = "none"  # "none" | "per_head" | "per_head_fixed" (no learned gain)
    softcap: float | None = None
    rope_theta: float = 10000.0
    attn_backend: str = "flex"  # "flex" | "eager" (reference, for tests)

    def __post_init__(self):
        assert self.qk_norm in ("none", "per_head", "per_head_fixed")
        assert self.d_model % self.n_head == 0
        if self.mlp_hidden is None:
            self.mlp_hidden = 64 * math.ceil(8 * self.d_model / 3 / 64)

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head


PRESETS = {
    "125m": {"n_layer": 12, "n_head": 12, "d_model": 768},
    "350m": {"n_layer": 24, "n_head": 16, "d_model": 1024},
}


# ---------- attention ----------

_BLOCK_MASKS: dict = {}
_COMPILED_FLEX = None


def _causal(b, h, q_idx, kv_idx):
    return q_idx >= kv_idx


def _block_mask(L: int, device) -> object:
    key = (L, str(device))
    if key not in _BLOCK_MASKS:
        _BLOCK_MASKS[key] = create_block_mask(_causal, None, None, L, L, device=device)
    return _BLOCK_MASKS[key]


def attend(q, k, v, scale: float, softcap: float | None, backend: str = "flex") -> torch.Tensor:
    """Causal attention on [B, H, L, D] tensors, with optional logit soft-capping. Returns [B, H, L, D]."""
    if backend == "eager":
        s = (q @ k.mT) * scale
        if softcap is not None:
            s = softcap * torch.tanh(s / softcap)
        L = q.shape[-2]
        s = s.masked_fill(torch.ones(L, L, dtype=torch.bool, device=q.device).triu(1), float("-inf"))
        return torch.softmax(s, dim=-1) @ v

    global _COMPILED_FLEX
    fn = flex_attention
    if q.is_cuda:
        _COMPILED_FLEX = _COMPILED_FLEX or torch.compile(flex_attention, dynamic=False)
        fn = _COMPILED_FLEX
    score_mod = None
    if softcap is not None:

        def score_mod(s, b, h, q_idx, kv_idx):
            return softcap * torch.tanh(s / softcap)

    return fn(q, k, v, score_mod=score_mod, block_mask=_block_mask(q.shape[-2], q.device), scale=scale)


def rope_tables(L: int, head_dim: int, theta: float, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    ang = torch.outer(torch.arange(L, device=device).float(), inv)
    ang = torch.cat([ang, ang], dim=-1)
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-x2, x1], dim=-1) * sin


class Attention(nn.Module):
    def __init__(self, cfg: GPTConfig, layer_idx: int):
        super().__init__()
        self.cfg, self.layer_idx = cfg, layer_idx
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        if cfg.qk_norm in ("per_head", "per_head_fixed"):
            gain = cfg.qk_norm == "per_head"  # the fixed variant has no learnable gain, so it cannot grow rho
            self.q_norm = nn.RMSNorm(cfg.head_dim, eps=1e-6, elementwise_affine=gain)
            self.k_norm = nn.RMSNorm(cfg.head_dim, eps=1e-6, elementwise_affine=gain)
        self.scale = cfg.head_dim**-0.5

    def forward(self, x, cos, sin, observer=None):
        B, L, _ = x.shape
        H, D = self.cfg.n_head, self.cfg.head_dim
        q, k, v = self.qkv(x).view(B, L, 3, H, D).permute(2, 0, 3, 1, 4)  # each [B, H, L, D]
        if self.cfg.qk_norm in ("per_head", "per_head_fixed"):
            q, k = self.q_norm(q), self.k_norm(k)
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)  # keep q/k/v in one dtype under autocast
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = attend(q, k, v, self.scale, self.cfg.softcap, self.cfg.attn_backend)
        y = y.transpose(1, 2)  # [B, L, H, D]
        if observer is not None:
            new = observer.observe(self.layer_idx, q, k, v, y, self.scale, softcap=self.cfg.softcap)
            y = y if new is None else new
        return self.proj(y.reshape(B, L, H * D))


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.gate_up = nn.Linear(cfg.d_model, 2 * cfg.mlp_hidden, bias=False)
        self.down = nn.Linear(cfg.mlp_hidden, cfg.d_model, bias=False)

    def forward(self, x):
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig, layer_idx: int):
        super().__init__()
        self.ln1 = nn.RMSNorm(cfg.d_model, eps=1e-6)
        self.attn = Attention(cfg, layer_idx)
        self.ln2 = nn.RMSNorm(cfg.d_model, eps=1e-6)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin, observer=None):
        x = x + self.attn(self.ln1(x), cos, sin, observer)
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layer))
        self.ln_f = nn.RMSNorm(cfg.d_model, eps=1e-6)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight  # tied
        cos, sin = rope_tables(cfg.seq_len, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self._observer = None
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith(("proj.weight", "down.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def set_observer(self, observer) -> None:
        self._observer = observer

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        L = idx.shape[1]
        assert L <= self.cfg.seq_len
        cos, sin = self.cos[:L], self.sin[:L]
        x = self.wte(idx)
        for block in self.blocks:
            x = block(x, cos, sin, self._observer)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))
        return logits, loss
