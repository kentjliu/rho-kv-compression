import math

import torch

from kvrho.compressors.qjl import qjl_scores


def test_qjl_unbiased_with_closed_form_variance():
    d, m, trials = 64, 128, 2000
    g = torch.Generator().manual_seed(1)
    q = torch.randn(d, generator=g, dtype=torch.float64) * 0.5
    k = torch.randn(d, generator=g, dtype=torch.float64) * 0.2
    s = (q @ k).item()

    est = torch.empty(trials, dtype=torch.float64)
    for t in range(trials):
        S = torch.randn(m, d, generator=g, dtype=torch.float64)
        signs = torch.sign(k[None] @ S.T)
        est[t] = qjl_scores(q[None], S, signs, k.norm()[None])[0, 0]

    var = (math.pi / 2 * q.norm() ** 2 * k.norm() ** 2 - s**2).item() / m
    se = math.sqrt(var / trials)
    assert abs(est.mean().item() - s) < 4 * se
    assert abs(est.var().item() / var - 1) < 0.15
