import pytest
import torch


def make_head(n=256, d=64, L=32, q_scale=2.0, seed=0):
    """Synthetic head: unit-ball keys, values with ||v|| <= 1, queries of norm about q_scale."""
    g = torch.Generator().manual_seed(seed)
    K = torch.randn(n, d, generator=g, dtype=torch.float64)
    K = K / K.norm(dim=-1, keepdim=True) * torch.rand(n, 1, generator=g, dtype=torch.float64)
    V = torch.randn(n, d, generator=g, dtype=torch.float64)
    V = V / V.norm(dim=-1, keepdim=True).clamp_min(1.0)
    Q = torch.randn(L, d, generator=g, dtype=torch.float64)
    Q = Q / Q.norm(dim=-1, keepdim=True) * q_scale
    return Q, K, V


@pytest.fixture
def head():
    return make_head()
