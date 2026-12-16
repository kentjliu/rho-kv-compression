"""Coreset baselines: exact sizes, balanced halving, and an advantage over uniform sampling at small rho."""

import torch

from kvrho.compressors import KernelHalving, UniformSubset, exact_attention
from kvrho.compressors.bits import generator
from kvrho.compressors.coreset import coreset_kernel, greedy_halve


def clustered_head(n=512, d=8, n_clusters=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(n_clusters, d, generator=g, dtype=torch.float64)
    centers = centers / centers.norm(dim=-1, keepdim=True)
    lab = torch.randint(0, n_clusters, (n,), generator=g)
    K = centers[lab] * 0.8 + 0.15 * torch.randn(n, d, generator=g, dtype=torch.float64)
    V = torch.randn(n, d, generator=g, dtype=torch.float64)
    V = V / V.norm(dim=-1, keepdim=True).clamp_min(1.0)
    return K, V


def test_sizes_are_exact():
    K, V = clustered_head()
    calib = torch.randn(2, 16, 8, dtype=K.dtype)
    for t in (1, 7, 64, 100, 511, 512, 600):
        for c in (UniformSubset(t=t), KernelHalving(t=t)):
            idx = c.select(K, V, calib)
            assert len(idx) == min(t, 512) and len(set(idx.tolist())) == len(idx)


def test_greedy_halve_balances_better_than_random():
    K, V = clustered_head()
    G = coreset_kernel(K, V, rho_q=2.0)
    ones = torch.ones(len(K), dtype=G.dtype)

    def discrepancy(half):
        s = -ones.clone()
        s[half] = 1.0
        return (s @ G @ s).item()  # ||sum_i s_i x_i||^2 in kernel space

    greedy = discrepancy(greedy_halve(G, generator(0, "t")))
    rand = sum(discrepancy(torch.randperm(len(K))[: len(K) // 2]) for _ in range(10)) / 10
    assert greedy < 0.5 * rand


def test_kernel_halving_beats_uniform_at_small_rho():
    """Cohen reports 3-5x fewer pairs than uniform sampling for rho <= 4 on synthetic data; check the direction."""
    errs = {"uniform": 0.0, "halving": 0.0}
    for seed in range(8):
        K, V = clustered_head(seed=seed)
        g = torch.Generator().manual_seed(100 + seed)
        Q = torch.randn(64, 8, generator=g, dtype=K.dtype)
        Q = 2.0 * Q / Q.norm(dim=-1, keepdim=True)  # query radius 2 (small rho)
        calib = Q[:16][None]
        _, o = exact_attention(Q, K, V)
        for name, c in (
            ("uniform", UniformSubset(t=32, seed=seed)),
            ("halving", KernelHalving(t=32, seed=seed)),
        ):
            errs[name] += (c.attend(c.fit(K, V, calib), Q) - o).norm(dim=-1).max().item()
    assert errs["halving"] < 0.8 * errs["uniform"], errs
