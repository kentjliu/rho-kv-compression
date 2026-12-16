"""Week-1 test 1: the kvrho attention function is exact, and captured Q/K/V reproduce each layer's attention.

Uses tiny randomly initialized models (no downloads) for every architecture family in the project.
"""

import pytest
import torch
from transformers import (
    AutoModelForCausalLM,
    Gemma3TextConfig,
    GPTNeoXConfig,
    LlamaConfig,
    Olmo2Config,
    Qwen2Config,
)

from kvrho.capture import install, visible

SMALL = {
    "vocab_size": 128,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "max_position_embeddings": 256,
}

CONFIGS = {
    "llama_gqa": lambda: LlamaConfig(**SMALL, num_key_value_heads=2),
    "qwen2_gqa": lambda: Qwen2Config(**SMALL, num_key_value_heads=2),
    "olmo2_qknorm": lambda: Olmo2Config(**SMALL, num_key_value_heads=4),
    "gemma3_sliding": lambda: Gemma3TextConfig(
        **SMALL, num_key_value_heads=2, head_dim=16, sliding_window=8, sliding_window_pattern=2
    ),
    "pythia_neox": lambda: GPTNeoXConfig(**SMALL, rotary_pct=0.25),
}

SEQ = 40


def build(name):
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(CONFIGS[name](), attn_implementation="sdpa").eval()
    ids = torch.randint(0, 128, (1, SEQ), generator=torch.Generator().manual_seed(1))
    return model, ids


@pytest.mark.parametrize("name", CONFIGS)
def test_passthrough_matches_sdpa(name):
    model, ids = build(name)
    with torch.no_grad():
        ref = model(ids).logits
        install(model)
        out = model(ids).logits
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


@pytest.mark.parametrize("name", CONFIGS)
def test_captured_qkv_reproduce_attention(name):
    model, ids = build(name)
    tap = install(model)
    positions = [0, 5, 17, 39]
    with torch.no_grad(), tap.capturing(positions, store_output=True):
        model(ids)

    assert len(tap.captures) == model.config.num_hidden_layers
    for cap in tap.captures.values():
        for h in range(cap.q.shape[0]):
            kv = h // cap.n_rep
            for j, p in enumerate(positions):
                s = visible(p, cap.k.shape[1], cap.sliding_window)
                a = torch.softmax(cap.q[h, j] @ cap.k[kv, s].T, dim=-1)
                torch.testing.assert_close(a @ cap.v[kv, s], cap.out[h, j], rtol=1e-4, atol=1e-5)


def test_gemma3_records_sliding_and_global_layers():
    model, ids = build("gemma3_sliding")
    tap = install(model)
    with torch.no_grad(), tap.capturing([SEQ - 1]):
        model(ids)
    windows = {cap.sliding_window for cap in tap.captures.values()}
    assert None in windows and 8 in windows


def test_head_view_stacks_gqa_group():
    model, ids = build("llama_gqa")
    tap = install(model)
    with torch.no_grad(), tap.capturing([10, 20]):
        model(ids)
    Q, K, V = tap.captures[0].head(kv_head=1, upto=15)
    assert Q.shape == (2 * 2, 16) and K.shape == (15, 16) and V.shape == (15, 16)
