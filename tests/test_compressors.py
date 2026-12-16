"""attend_lse / merge, H2O selection, and TurboQuant."""

import math

import torch

from kvrho.compressors import H2O, QJL, Exact, TurboQuant, exact_attention, merge_attention
from kvrho.compressors.turboquant import lloyd_max_gaussian, mse_quantize, random_rotation

from .conftest import make_head


def test_merge_of_split_keys_equals_full_attention(head):
    Q, K, V = head
    ex = Exact()
    o1, l1 = ex.attend_lse(ex.fit(K[:100], V[:100]), Q)
    o2, l2 = ex.attend_lse(ex.fit(K[100:], V[100:]), Q)
    o, lse = merge_attention(o1, l1, o2, l2)
    torch.testing.assert_close(o, exact_attention(Q, K, V)[1])
    torch.testing.assert_close(lse, torch.logsumexp(Q @ K.T, dim=-1))


def test_h2o_keeps_sinks_recent_and_heavy():
    _, K, V = make_head(n=200, d=16, L=8, seed=1)
    c = H2O(n_sink=4, recent_frac=0.5, t=40)
    calib = torch.randn(2, 30, 16, dtype=K.dtype)  # [g, m, d]: queries at context positions 170..199
    idx = c.fit(K, V, calib).idx.tolist()
    assert len(idx) == 40 and set(range(4)) <= set(idx) and set(range(182, 200)) <= set(idx)


def test_h2o_accumulated_attention_is_causal():
    K = torch.randn(10, 4, dtype=torch.float64)
    calib = torch.randn(1, 3, 4, dtype=torch.float64)  # positions 7, 8, 9
    score = H2O.accumulated_attention(K, calib)
    # key 9 is visible only to the query at position 9, which puts mass a <= 1 on it
    a9 = torch.softmax(calib[0, 2] @ K.T, dim=-1)[9]
    assert torch.isclose(score[9], a9) and torch.isclose(score.sum(), torch.tensor(3.0, dtype=score.dtype))


def test_h2o_full_budget_is_exact(head):
    Q, K, V = head
    c = H2O(t=K.shape[0])
    o = c.attend(c.fit(K, V, torch.randn(1, 8, K.shape[1], dtype=K.dtype)), Q)
    torch.testing.assert_close(o, exact_attention(Q, K, V)[1])


def test_lloyd_max_matches_known_1bit_codebook():
    c = lloyd_max_gaussian(1)
    assert torch.allclose(c.abs(), torch.full((2,), math.sqrt(2 / math.pi), dtype=c.dtype), atol=1e-3)


def test_turboquant_mse_error_drops_with_bits(head):
    _, K, _ = head
    Pi = random_rotation(K.shape[1], 0).to(K)
    errs = [(mse_quantize(K, b, Pi) - K).pow(2).sum(-1).mean().item() for b in (1, 2, 3, 4)]
    assert errs == sorted(errs, reverse=True) and errs[-1] < 0.02 * K.pow(2).sum(-1).mean().item()


def test_turboquant_inner_products_unbiased():
    Q, K, V = make_head(n=16, d=32, L=4, seed=2)
    est = torch.stack(
        [TurboQuant(b=2, seed=s).scores(TurboQuant(b=2, seed=s).fit(K, V), Q) for s in range(400)]
    )
    true = Q @ K.T
    se = est.std(0) / math.sqrt(est.shape[0])
    assert ((est.mean(0) - true).abs() <= 4 * se + 1e-9).float().mean() > 0.97


def test_turboquant_beats_qjl_at_equal_bits(head):
    """At the same per-key bits, the MSE stage should cut inner-product error well below plain QJL."""
    Q, K, V = head
    d = K.shape[1]
    tq_err = sum(
        (TurboQuant(b=3, seed=s).scores(TurboQuant(b=3, seed=s).fit(K, V), Q) - Q @ K.T).pow(2).mean()
        for s in range(5)
    )
    m = 3 * d + 16  # TurboQuant uses 3d + 32 bits; QJL uses m + 16
    qjl = [QJL(seed=s, m=m) for s in range(5)]
    from kvrho.compressors.qjl import qjl_scores

    qjl_err = sum(
        (qjl_scores(Q, st.S, st.signs, st.norms) - Q @ K.T).pow(2).mean() for st in (c.fit(K, V) for c in qjl)
    )
    assert tq_err < 0.5 * qjl_err


def test_centering_removes_shared_key_component():
    """With a large shared key offset (as in real late layers), centering cuts per-token score error a lot,
    and the estimates stay unbiased (the shift is added back exactly)."""
    Q, K, V = make_head(n=128, d=32, L=8, seed=5)
    K_off = K + 20.0 * torch.ones(32, dtype=K.dtype) / math.sqrt(32)
    true = Q @ K_off.T
    for cls, kw in [(QJL, {"m": 256}), (TurboQuant, {"b": 3})]:
        plain = cls(**kw)
        cent = cls(center=True, **kw)
        e_plain = (plain.scores(plain.fit(K_off, V), Q) - true).pow(2).mean()
        e_cent = (cent.scores(cent.fit(K_off, V), Q) - true).pow(2).mean()
        assert e_cent < 0.05 * e_plain, cls.__name__
