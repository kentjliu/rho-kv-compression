"""Patch mode and per-head delta-KL on tiny models."""

from functools import partial

import pytest
import torch
from transformers import AutoModelForCausalLM

from kvrho.capture import PatchSpec, install
from kvrho.compressors import H2O, QJL, Exact, TopKOracle, TurboQuant
from kvrho.eval import per_head_dkl
from kvrho.eval.dkl import continuation_kl, logits_of
from kvrho.train.model import GPT, GPTConfig

from .test_capture import CONFIGS

N_CTX, SEQ = 48, 64


def build(name):
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(CONFIGS[name](), attn_implementation="sdpa").eval()
    ids = torch.randint(0, 128, (1, SEQ), generator=torch.Generator().manual_seed(1))
    return model, ids


def patched_kl(model, ids, comp, layer=1, kv_head=0):
    tap = install(model)
    with torch.no_grad():
        ref = logits_of(model, ids)
        with tap.patching(PatchSpec(layer, kv_head, comp, N_CTX)):
            out = logits_of(model, ids)
    return continuation_kl(ref, out, N_CTX), ref, out


@pytest.mark.parametrize("name", ["llama_gqa", "qwen2_gqa", "olmo2_qknorm", "pythia_neox"])
def test_exact_patch_changes_nothing(name):
    model, ids = build(name)
    dkl, ref, out = patched_kl(model, ids, Exact())
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
    assert abs(dkl) < 1e-9


def test_exact_patch_on_e2_model():
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=96, n_layer=2, n_head=2, d_model=32, seq_len=SEQ)).eval()
    ids = torch.randint(0, 96, (1, SEQ))
    dkl, ref, out = patched_kl(model, ids, Exact(), layer=1)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
    assert abs(dkl) < 1e-9


def test_compression_only_affects_continuation():
    model, ids = build("llama_gqa")
    c = TopKOracle(t=4)
    _, ref, out = patched_kl(model, ids, c)
    torch.testing.assert_close(out[0, :N_CTX], ref[0, :N_CTX])
    assert (out[0, N_CTX:] - ref[0, N_CTX:]).abs().max() > 1e-4


def test_dkl_shrinks_with_budget():
    model, ids = build("llama_gqa")
    small = patched_kl(model, ids, TopKOracle(t=2))[0]
    large = patched_kl(model, ids, TopKOracle(t=N_CTX - 1))[0]
    full = patched_kl(model, ids, TopKOracle(t=N_CTX))[0]
    assert small > large > full - 1e-12 and full < 1e-8

    qjl_small = sum(patched_kl(model, ids, QJL(m=8, seed=s))[0] for s in range(3))
    qjl_large = sum(patched_kl(model, ids, QJL(m=2048, seed=s))[0] for s in range(3))
    assert qjl_large < qjl_small


def test_per_head_dkl_table():
    model, ids = build("llama_gqa")
    methods = {"exact": Exact, "qjl": QJL, "turboquant": TurboQuant, "h2o": H2O, "topk": TopKOracle}
    df = per_head_dkl(model, ids, N_CTX, heads=[(0, 0), (1, 1)], methods=methods, budget_fracs=[0.1, 0.3])
    assert len(df) == 2 * 5 * 2
    ok = df.dropna(subset=["dkl"])
    compressed = ok[ok.method != "exact"]
    assert len(compressed) > 0 and (compressed.bits <= compressed.budget_bits).all()
    assert (ok[ok.method == "exact"].dkl.abs() < 1e-9).all()


@pytest.mark.parametrize("name", ["llama_gqa", "qwen2_gqa", "olmo2_qknorm", "pythia_neox"])
def test_fast_matches_reference(name):
    from functools import partial

    from kvrho.eval import per_head_dkl_fast

    model, ids = build(name)
    methods = {
        "exact": Exact,
        "qjl": partial(QJL, b_v=4),
        "tq": partial(TurboQuant, b_v=4, center=True),
        "h2o": H2O,
        "topk": TopKOracle,
    }
    kw = {"heads": [(0, 0), (2, 1)], "methods": methods, "budget_fracs": [0.25, 0.6], "calib_len": 32}
    slow = per_head_dkl(model, ids, N_CTX, **kw)
    fast = per_head_dkl_fast(model, ids, N_CTX, **kw)
    assert slow.dkl.isna().equals(fast.dkl.isna())
    ok = slow.dkl.notna()
    torch.testing.assert_close(
        torch.tensor(fast.dkl[ok].values), torch.tensor(slow.dkl[ok].values), rtol=1e-3, atol=1e-8
    )


def test_fast_leaves_cache_reusable():
    """Running a patched evaluation must not change the reference (the prefilled cache is never mutated)."""
    from kvrho.eval import per_head_dkl_fast

    model, ids = build("llama_gqa")
    df = per_head_dkl_fast(
        model, ids, N_CTX, heads=[(1, 0)], methods={"topk": TopKOracle, "exact": Exact}, budget_fracs=[0.1]
    )
    assert df[df.method == "exact"].dkl.abs().max() < 1e-9 and df[df.method == "topk"].dkl.iloc[0] > 1e-6


def test_fast_matches_reference_on_gemma3_global_layers():
    from kvrho.eval import per_head_dkl_fast

    model, ids = build("gemma3_sliding")
    tap = install(model)
    with torch.no_grad(), tap.capturing(positions=[N_CTX]):
        model(ids)
    global_layers = [layer for layer, cap in tap.captures.items() if cap.sliding_window is None]
    assert global_layers
    kw = {
        "heads": [(global_layers[0], 1)],
        "methods": {"topk": TopKOracle, "h2o": H2O},
        "budget_fracs": [0.25],
        "calib_len": 32,
    }
    slow = per_head_dkl(model, ids, N_CTX, **kw)
    fast = per_head_dkl_fast(model, ids, N_CTX, **kw)
    torch.testing.assert_close(
        torch.tensor(fast.dkl.values), torch.tensor(slow.dkl.values), rtol=1e-3, atol=1e-8
    )


def test_multi_head_dkl_single_head_matches_per_head_and_exact_is_zero():
    from kvrho.eval import multi_head_dkl, per_head_dkl_fast

    model, ids = build("llama_gqa")
    one = per_head_dkl_fast(
        model, ids, N_CTX, heads=[(1, 0)], methods={"topk": TopKOracle}, budget_fracs=[0.25]
    )
    multi = multi_head_dkl(
        model, ids, N_CTX, {"a": {(1, 0): TopKOracle}, "exact": {(0, 0): Exact, (1, 1): Exact}}, 0.25
    ).set_index("assignment")
    assert abs(multi.loc["a", "dkl"] - one.dkl.iloc[0]) < 1e-9 * max(1.0, abs(one.dkl.iloc[0])) + 1e-12
    assert abs(multi.loc["exact", "dkl"]) < 1e-9 and multi.loc["exact", "n_heads"] == 2


def test_multi_head_patches_every_head_and_compounds():
    from kvrho.eval import multi_head_dkl

    model, ids = build("llama_gqa")
    heads = [(layer, h) for layer in range(4) for h in range(2)]
    res = multi_head_dkl(
        model,
        ids,
        N_CTX,
        {f"h{i}": {hd: TopKOracle} for i, hd in enumerate(heads)} | {"all": dict.fromkeys(heads, TopKOracle)},
        0.1,
    ).set_index("assignment")
    singles = res.drop(index="all")
    assert res.loc["all", "n_heads"] == 8 and (res.bits <= res.budget_bits).all()
    assert res.loc["all", "dkl"] > singles.dkl.max()  # compressing everything hurts more than any one head


def softcap_e2_model(cap=2.0):
    """Tiny E2 model with a small logit soft-cap, so the cap binds on random weights."""
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=96, n_layer=2, n_head=2, d_model=32, seq_len=SEQ, softcap=cap)
    model = GPT(cfg).eval()
    for block in model.blocks:  # scale q/k up so scores exceed the cap
        block.attn.qkv.weight.data[: 2 * cfg.d_model] *= 20
    return model, torch.randint(0, 96, (1, SEQ), generator=torch.Generator().manual_seed(1))


class UncappedExact(Exact):
    """Exact attention that ignores the layer's soft-cap (to check the tests can see a missing cap)."""

    softcap = property(lambda self: None, lambda self, value: None)


def test_exact_patch_on_softcap_e2_model():
    model, ids = softcap_e2_model()
    for comp in (Exact(), H2O(t=N_CTX), TopKOracle(t=N_CTX)):  # keep-everything subsets are exact too
        dkl, ref, out = patched_kl(model, ids, comp, layer=1)
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
        assert abs(dkl) < 1e-9
    dkl, ref, out = patched_kl(model, ids, UncappedExact(), layer=1)
    assert dkl > 1e-4  # dropping the cap from the compressed part changes the predictions


def test_softcap_reaches_selection_and_per_token_methods():
    from kvrho.compressors import cap_scores

    torch.manual_seed(0)
    K, Q = 4 * torch.randn(40, 8), 4 * torch.randn(2, 16, 8)
    raw = H2O.accumulated_attention(K, Q)
    capped = H2O.accumulated_attention(K, Q, softcap=2.0)
    assert not torch.allclose(raw, capped)
    s = cap_scores(Q @ K.T, 2.0)
    assert s.abs().max() <= 2.0 and torch.equal(cap_scores(s, None), s)

    model, ids = softcap_e2_model()
    tap = install(model)
    with torch.no_grad(), tap.capturing(positions=range(N_CTX, SEQ)):
        model(ids)
    q = tap.captures[1].q.float()  # softmax scale already folded in
    assert (q @ tap.captures[1].k.float().mT).abs().max() > 4.0  # the cap (2.0) binds
    methods = {"tq": partial(TurboQuant, b_v=4, center=True), "qjl": partial(QJL, b_v=4), "h2o": H2O}
    df = per_head_dkl(model, ids, N_CTX, heads=[(1, 0)], methods=methods, budget_fracs=[0.5], calib_len=32)
    assert df.dkl.notna().all() and (df.dkl > -1e-12).all() and (df.dkl < 1.0).all()


def test_h2o_and_topk_select_by_capped_attention():
    """Selection must rank keys by the attention the capped model actually computes."""
    torch.manual_seed(0)
    n, m, cap = 64, 16, 1.0
    K, Q = 6 * torch.randn(n, 8), 6 * torch.randn(1, m, 8)

    def capped_attention(Q, mask=None):
        s = cap * torch.tanh(Q @ K.T / cap)
        return torch.softmax(s if mask is None else s.masked_fill(mask, float("-inf")), dim=-1)

    future = torch.arange(n)[None, :] > torch.arange(n - m, n)[:, None]
    h2o = H2O(n_sink=0, recent_frac=0.0, t=8)
    h2o.softcap = cap
    expect = set(capped_attention(Q, future).sum(dim=(0, 1)).topk(8).indices.tolist())
    assert set(h2o.select(K, None, Q).tolist()) == expect
    h2o.softcap = None
    assert set(h2o.select(K, None, Q).tolist()) != expect  # the cap changes the choice on this data

    top = TopKOracle(t=8)
    top.softcap = cap
    expect = set(capped_attention(Q[0]).mean(dim=0).topk(8).indices.tolist())
    assert set(top.select(K, None, Q).tolist()) == expect
