import torch

from kvrho.stats import centered_rho, gamma, raw_rho


def test_gamma_bounded_by_raw_rho_squared(head):
    Q, K, V = head
    assert (gamma(Q, K, V) <= raw_rho(Q, K) ** 2 + 1e-9).all()


def test_centered_rho_shift_invariant_and_below_raw(head):
    Q, K, _ = head
    shift = torch.full((K.shape[1],), 5.0, dtype=K.dtype)
    r0, r1 = centered_rho(Q, K), centered_rho(Q, K + shift)
    assert abs(r0 - r1) / r0 < 0.02
    assert centered_rho(Q, K + shift) < raw_rho(Q, K + shift)


def test_logit_spread_bounded_by_centered_radius(head):
    from kvrho.stats import enclosing_center, logit_spread

    Q, K, _ = head
    radius = (K - enclosing_center(K, iters=2000)).norm(dim=-1).max()
    assert (logit_spread(Q, K) <= 2 * radius * Q.norm(dim=-1) * 1.05).all()


def test_gamma_normalized_bounded_by_rho_with_large_values(head):
    from kvrho.stats import gamma_normalized

    Q, K, V = head
    assert (gamma_normalized(Q, K, 8 * V) <= raw_rho(Q, K) ** 2 + 1e-9).all()


def test_oracle_subset_error_matches_topk_and_bound(head):
    from kvrho.compressors import TopKOracle
    from kvrho.stats import oracle_subset_error, oracle_tail_mass

    Q, K, V = head
    for f in (0.05, 0.3):
        c = TopKOracle(t=max(1, int(-(-f * K.shape[0] // 1))))
        o_t = c.attend(c.fit(K, V, Q), Q)
        o = torch.softmax(Q @ K.T, dim=-1) @ V
        assert torch.isclose(oracle_subset_error(Q, K, V, f), (o - o_t).norm(dim=-1).mean())
        assert oracle_subset_error(Q, K, V, f) <= 2 * oracle_tail_mass(Q, K, f) + 1e-12


def test_abs_cosines_bounds_and_centering(head):
    from kvrho.stats import abs_cosines, head_stats

    Q, K, V = head
    c = abs_cosines(Q, K)
    assert c.shape == (Q.shape[0], K.shape[0]) and (c <= 1 + 1e-9).all() and (c >= 0).all()
    # a query parallel to one key has cosine 1 with it
    assert abs(abs_cosines(K[3:4] * 2.5, K)[0, 3].item() - 1) < 1e-9
    # keys and queries sharing a large common direction (as with massive activations): raw cosines go to ~1,
    # centered cosines ignore the shift entirely
    shift = torch.full((K.shape[1],), 50.0, dtype=K.dtype)
    Qs = Q + shift
    stats = head_stats(Qs[None], (K + shift)[None], V[None], budgets=(0.1,), iters=50)
    assert stats["cos_qmax_med_raw"][0] > 0.99 > stats["cos_qmax_med_centered"][0]
    assert torch.allclose(abs_cosines(Qs, K + shift, center=True), abs_cosines(Qs, K, center=True))


def test_context_tail_mass_is_causal_and_matches_manual():
    from kvrho.stats import context_tail_mass

    g = torch.Generator().manual_seed(3)
    K = torch.randn(30, 8, generator=g, dtype=torch.float64)
    Qc = torch.randn(2, 5, 8, generator=g, dtype=torch.float64)  # 2 query heads, last 5 context positions
    mu = context_tail_mass(Qc, K, 0.2)
    # manual: causal attention for each query, T = top-6 keys by summed attention
    rows = []
    for h in range(2):
        for j in range(5):
            p = 25 + j
            s = Qc[h, j] @ K[: p + 1].T
            a = torch.zeros(30, dtype=K.dtype)
            a[: p + 1] = torch.softmax(s, dim=-1)
            rows.append(a)
    A = torch.stack(rows)
    T = A.sum(0).topk(6).indices
    assert torch.isclose(mu, (1 - A[:, T].sum(-1)).mean())
    # batched over KV heads gives the same per-head values
    Kb, Qb = torch.stack([K, K * 2]), torch.stack([Qc, Qc])
    assert torch.isclose(context_tail_mass(Qb, Kb, 0.2)[0], mu)


def test_softcap_stats_use_capped_attention():
    from kvrho.stats import attention_weights, context_tail_mass, head_stats, oracle_tail_mass

    g = torch.Generator().manual_seed(5)
    K = 3 * torch.randn(40, 8, generator=g, dtype=torch.float64)
    V = torch.randn(40, 8, generator=g, dtype=torch.float64)
    Q = 3 * torch.randn(12, 8, generator=g, dtype=torch.float64)
    cap = 2.0
    a = torch.softmax(cap * torch.tanh(Q @ K.T / cap), dim=-1)
    assert torch.allclose(attention_weights(Q, K, cap), a)
    T = a.mean(0).topk(10).indices
    assert torch.isclose(oracle_tail_mass(Q, K, 0.25, cap), (1 - a[:, T].sum(-1)).mean())

    raw, capped = head_stats(Q, K, V, budgets=(0.25,), iters=50), head_stats(Q, K, V, (0.25,), 50, cap)
    for k in ("rho_centered", "logit_spread_med", "cos_max_raw"):  # raw-score statistics ignore the cap
        assert torch.equal(raw[k], capped[k])
    assert torch.equal(raw["logit_spread_capped_med"], raw["logit_spread_med"])
    assert capped["logit_spread_capped_med"] <= 2 * cap < raw["logit_spread_med"]
    assert not torch.isclose(raw["mu_0.25"], capped["mu_0.25"])

    # deployable estimate: same causal construction as the uncapped manual check, with capped scores
    Qc = 3 * torch.randn(2, 5, 8, generator=g, dtype=torch.float64)
    rows = []
    for h in range(2):
        for j in range(5):
            p = 35 + j
            w = torch.zeros(40, dtype=K.dtype)
            w[: p + 1] = torch.softmax(cap * torch.tanh(Qc[h, j] @ K[: p + 1].T / cap), dim=-1)
            rows.append(w)
    A = torch.stack(rows)
    T = A.sum(0).topk(10).indices
    assert torch.isclose(context_tail_mass(Qc, K, 0.25, cap), (1 - A[:, T].sum(-1)).mean())
    assert not torch.isclose(context_tail_mass(Qc, K, 0.25), context_tail_mass(Qc, K, 0.25, cap))


def test_context_tail_mass_quantile_matches_per_query_values():
    from kvrho.stats import context_tail_mass

    g = torch.Generator().manual_seed(7)
    K = 2 * torch.randn(30, 8, generator=g, dtype=torch.float64)
    Qc = 2 * torch.randn(2, 5, 8, generator=g, dtype=torch.float64)
    rows = []
    for h in range(2):
        for j in range(5):
            p = 25 + j
            w = torch.zeros(30, dtype=K.dtype)
            w[: p + 1] = torch.softmax(Qc[h, j] @ K[: p + 1].T, dim=-1)
            rows.append(w)
    A = torch.stack(rows)
    T = A.sum(0).topk(6).indices
    per_query = 1 - A[:, T].sum(-1)
    assert torch.isclose(context_tail_mass(Qc, K, 0.2, quantile=0.9), torch.quantile(per_query, 0.9))
    assert torch.isclose(context_tail_mass(Qc, K, 0.2, quantile=1.0), per_query.max())
    assert torch.isclose(context_tail_mass(Qc, K, 0.2), per_query.mean())
    Kb, Qb = torch.stack([K, K]), torch.stack([Qc, Qc])
    assert torch.allclose(
        context_tail_mass(Qb, Kb, 0.2, quantile=0.9), torch.quantile(per_query, 0.9).expand(2)
    )


def test_h2o_tail_mass_uses_h2o_kept_set_and_matches_manual():
    import importlib.util
    from pathlib import Path

    from kvrho.compressors import H2O

    path = Path(__file__).resolve().parents[1] / "scripts" / "e3_context_stats.py"
    spec = importlib.util.spec_from_file_location("e3_context_stats", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    g = torch.Generator().manual_seed(11)
    K = 2 * torch.randn(2, 40, 8, generator=g)  # 2 KV heads
    Q = 2 * torch.randn(2, 3, 6, 8, generator=g)  # 3 query heads per KV head, last 6 context positions
    mu = mod.h2o_tail_mass(Q, K, 0.25)
    for h in range(2):
        idx = H2O(t=10).select(K[h], None, Q[h])
        assert set(range(4)) <= set(idx.tolist())  # sinks are always kept
        rows = []
        for r in range(3):
            for j in range(6):
                p = 34 + j
                w = torch.zeros(40)
                w[: p + 1] = torch.softmax(Q[h, r, j] @ K[h, : p + 1].T, dim=-1)
                rows.append(1 - w[idx].sum())
        assert torch.isclose(mu[h], torch.stack(rows).mean(), atol=1e-6)
