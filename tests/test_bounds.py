"""Checks of the proposal's T1 and T2 statements on synthetic heads."""

import math

import torch

from kvrho.compressors import QJL, exact_attention
from kvrho.stats import gamma, tail_mass

from .conftest import make_head


def test_t2_subset_bound_is_exact_identity(head):
    Q, K, V = head
    _, o = exact_attention(Q, K, V)
    g = torch.Generator().manual_seed(2)
    idx = torch.randperm(K.shape[0], generator=g)[:40]
    rest = torch.ones(K.shape[0], dtype=torch.bool)
    rest[idx] = False

    _, o_T = exact_attention(Q, K[idx], V[idx])
    _, o_rest = exact_attention(Q, K[rest], V[rest])
    mu = tail_mass(Q, K, idx)

    # o - o_T = mu * (o_{T^c} - o_T), hence ||o - o_T|| <= 2 mu
    assert torch.allclose(o - o_T, mu[:, None] * (o_rest - o_T), atol=1e-10)
    assert ((o - o_T).norm(dim=-1) <= 2 * mu + 1e-12).all()


def test_t1_first_order_bound_holds_at_small_noise():
    Q, K, V = make_head(n=128, d=32, L=16, q_scale=2.0, seed=3)
    m, trials = 2048, 200
    _, o = exact_attention(Q, K, V)

    sq_err = torch.zeros(Q.shape[0], dtype=torch.float64)
    for seed in range(trials):
        c = QJL(seed=seed, m=m)
        sq_err += (c.attend(c.fit(K, V), Q) - o).pow(2).sum(-1)
    sq_err /= trials

    bound = math.pi / (2 * m) * gamma(Q, K, V)
    assert (sq_err <= 1.5 * bound).all(), (sq_err / bound).max()
