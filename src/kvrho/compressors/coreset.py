"""Query-oblivious coreset baselines (subset methods: unweighted kept tokens, renormalized softmax).

Cohen (arXiv:2609.06327) and Liberty-Andoni-Kleiner (arXiv:2605.05602) define a coreset as an unweighted subset
S of key-value pairs whose attention output Attn_S(q) = A_S(q) / B_S(q), with A(q) = sum_i e^{q.k_i} v_i and
B(q) = sum_i e^{q.k_i}, stays within eps of the full output for every query of norm <= rho. That is exactly the
SubsetCompressor interface, so only the selection differs:

    UniformSubset:  uniform random subset (Cohen's sampling branch, Thm 3.7). On real heads, Cohen reports his
                    construction within ~1% of uniform sampling's error, so this is the practical baseline.
    KernelHalving:  discrepancy halving in the spirit of their construction, *simplified*: we balance the
                    vectors (phi(k_i) (x) v_i, phi(k_i)) with greedy pairwise signing in kernel space (as in kernel
                    thinning) instead of the Gram-Schmidt walk with an acceptance test. Not Cohen's exact algorithm.

KernelHalving kernel (keys centered at their mean c, values scaled to max norm 1, query radius rho_q):
    K_ij = exp(rho_q / kappa * <k_i - c, k_j - c> - rho_q * kappa) * (<v_i, v_j> + 1),   kappa = max ||k_i - c||
i.e. <phi(k_i), phi(k_j)> for the exponential feature map with the e^{-rho} normalization of Cohen's phi_0.
rho_q is the largest norm among the context's own queries (calibration="context"), so selection never sees
the queries being evaluated. The kernel ignores logit soft-capping (selection is query-oblivious); the
attention estimate over the kept set is capped like every other method's.
"""

from __future__ import annotations

import torch

from .bits import generator
from .topk import SubsetCompressor


class UniformSubset(SubsetCompressor):
    name = "uniform"

    def __init__(self, seed: int = 0, **kw):
        super().__init__(**kw)
        self.seed = seed

    def select(self, K, V, Q_calib):
        perm = torch.randperm(K.shape[0], generator=generator(self.seed, "uniform-subset"))
        return perm[: self.t].to(K.device)


def coreset_kernel(K: torch.Tensor, V: torch.Tensor, rho_q: float) -> torch.Tensor:
    Kc = K - K.mean(dim=0, keepdim=True)
    kappa = Kc.norm(dim=-1).max().clamp_min(1e-12)
    Vn = V / V.norm(dim=-1).max().clamp_min(1e-12)
    log_kernel = (rho_q / kappa) * (Kc @ Kc.T) - rho_q * kappa  # <= 0 on and near the diagonal
    return torch.exp(log_kernel) * (Vn @ Vn.T + 1)


def greedy_halve(G: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Split points (Gram matrix G) into two equal halves with a small kernel discrepancy; return one half.

    Points are paired in random order; each pair gets opposite signs, oriented to minimize the norm of the
    running signed sum sum_i s_i x_i (tracked through g_j = sum_i s_i G_ij). The +1 class is returned.
    """
    n = G.shape[0]
    order = torch.randperm(n, generator=gen).to(G.device)
    g = torch.zeros(n, dtype=G.dtype, device=G.device)
    keep = []
    for a, b in order[: n - n % 2].view(-1, 2).tolist():
        # adding (x_a - x_b) changes ||sum||^2 by 2(g_a - g_b) + const; pick the sign that decreases it
        s = -1.0 if g[a] > g[b] else 1.0
        g += s * (G[a] - G[b])
        keep.append(a if s > 0 else b)
    if n % 2:
        keep.append(order[-1].item())
    return torch.tensor(keep, device=G.device)


class KernelHalving(SubsetCompressor):
    name = "kernel_halving"
    calibration = "context"

    def __init__(self, seed: int = 0, **kw):
        super().__init__(**kw)
        self.seed = seed

    def select(self, K, V, Q_calib):
        n, t = K.shape[0], self.t
        if t >= n:
            return torch.arange(n, device=K.device)
        assert Q_calib is not None, "KernelHalving needs context queries to set the query radius"
        rho_q = Q_calib.reshape(-1, K.shape[1]).norm(dim=-1).max().item()
        gen = generator(self.seed, "kernel-halving")
        idx = torch.arange(n, device=K.device)
        G = coreset_kernel(K.double(), V.double(), rho_q)
        while len(idx) // 2 >= t:
            half = greedy_halve(G, gen)
            idx, G = idx[half], G[half][:, half]
        if len(idx) > t:  # final trim to the exact budget
            idx = idx[torch.randperm(len(idx), generator=gen)[:t].to(K.device)]
        return idx
