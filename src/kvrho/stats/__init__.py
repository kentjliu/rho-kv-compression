"""Per-head statistics: rho (raw and centered), Gamma, logit spread, and tail mass mu_T.

All functions take one KV head, or a batch of heads via leading dimensions:
    Q [..., L, d]  queries (softmax scale folded in; for GQA, the stacked queries of the group)
    K [..., n, d]  keys,   V [..., n, d]  values
Per-head results have shape [...]; per-query results have shape [..., L].

Soft-capped layers (attention c * tanh(s / c)): pass `softcap=c`. Every statistic built from attention weights
(Gamma, tail mass, subset error, output norm) then uses the capped weights the model actually computes. rho, the
logit spread, and the cosines describe the raw scores q.k and ignore the cap; `logit_spread_capped_med` in
head_stats is the spread after the cap.
"""

from __future__ import annotations

import math

import torch


def attention_weights(Q: torch.Tensor, K: torch.Tensor, softcap: float | None = None) -> torch.Tensor:
    """softmax(cap(Q K^T)) over keys: [..., L, n]."""
    s = Q @ K.mT
    if softcap is not None:
        s = softcap * torch.tanh(s / softcap)
    return torch.softmax(s, dim=-1)


def _max_norm(X: torch.Tensor) -> torch.Tensor:
    return X.norm(dim=-1).amax(dim=-1)


def raw_rho(Q: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    return _max_norm(Q) * _max_norm(K)


def enclosing_center(K: torch.Tensor, iters: int = 500) -> torch.Tensor:
    """Approximate minimum-enclosing-ball center (Badoiu-Clarkson): [..., d].

    After t iterations the radius is within a (1 + O(1/sqrt(t))) factor of optimal.
    TODO: check how Cohen (2026) computes the centered radius and match it.
    """
    c = K[..., 0, :].clone()
    for t in range(1, iters + 1):
        far_idx = (K - c[..., None, :]).norm(dim=-1).argmax(dim=-1)  # [...]
        far = torch.take_along_dim(K, far_idx[..., None, None], dim=-2).squeeze(-2)
        c += (far - c) / (t + 1)
    return c


def centered_radius(K: torch.Tensor, iters: int = 500) -> torch.Tensor:
    c = enclosing_center(K, iters)
    return (K - c[..., None, :]).norm(dim=-1).amax(dim=-1)


def centered_rho(Q: torch.Tensor, K: torch.Tensor, iters: int = 500) -> torch.Tensor:
    return _max_norm(Q) * centered_radius(K, iters)


def gamma(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, softcap: float | None = None) -> torch.Tensor:
    """Gamma(q) = ||q||^2 * sum_i a_i ||k_i||^2 ||v_i - o||^2, per query: [..., L]."""
    a = attention_weights(Q, K, softcap)  # [..., L, n]
    o = a @ V  # [..., L, d]
    # ||v_i - o_l||^2 = ||v_i||^2 - 2 <v_i, o_l> + ||o_l||^2
    dist2 = (V * V).sum(-1)[..., None, :] - 2 * o @ V.mT + (o * o).sum(-1)[..., :, None]
    k2 = (K * K).sum(-1)[..., None, :]
    return (Q * Q).sum(-1) * (a * k2 * dist2.clamp_min(0)).sum(-1)


def gamma_normalized(
    Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, softcap: float | None = None
) -> torch.Tensor:
    """Gamma with values rescaled to max norm 1, matching the theory's ||v_i|| <= 1 (so Gamma <= raw_rho^2).

    Real models have ||v|| well above 1; the resulting error bound is then relative to max_i ||v_i||.
    """
    return gamma(Q, K, V / _max_norm(V).clamp_min(1e-12)[..., None, None], softcap)


def logit_spread(Q: torch.Tensor, K: torch.Tensor, softcap: float | None = None) -> torch.Tensor:
    """Effective logit range seen by each query, max_i s_i - min_i s_i: [..., L].

    Softmax only depends on logit differences, so this is the data-dependent counterpart of rho
    (which bounds it: spread <= 2 * centered radius * ||q||).
    """
    s = Q @ K.mT
    if softcap is not None:
        s = softcap * torch.tanh(s / softcap)
    return s.amax(dim=-1) - s.amin(dim=-1)


def tail_mass(
    Q: torch.Tensor, K: torch.Tensor, idx: torch.Tensor, softcap: float | None = None
) -> torch.Tensor:
    """mu_T(q): attention mass outside the kept set T (indices [..., |T|]), per query: [..., L]."""
    a = attention_weights(Q, K, softcap)
    if idx.dim() == 1:
        return 1 - a[..., idx].sum(-1)
    return 1 - torch.take_along_dim(a, idx[..., None, :], dim=-1).sum(-1)


def oracle_tail_mass(
    Q: torch.Tensor, K: torch.Tensor, frac: float, softcap: float | None = None
) -> torch.Tensor:
    """Mean mu_T over queries, with T the top-ceil(frac * n) keys by mean attention (the T2 rule's T): [...]."""
    a = attention_weights(Q, K, softcap)
    t = max(1, math.ceil(frac * K.shape[-2]))
    idx = a.mean(dim=-2).topk(t, dim=-1).indices  # [..., t]
    kept = torch.take_along_dim(a, idx[..., None, :], dim=-1).sum(-1)  # [..., L]
    return (1 - kept).mean(dim=-1)


def gamma_centered(
    Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, softcap: float | None = None
) -> torch.Tensor:
    """Gamma with keys replaced by k_i - mean(k): the statistic for per-token sketches that center keys.

    With a soft-cap the shift is not exactly free (the cap acts on uncentered scores), so the weights a_i are
    computed from the original keys and only the ||k_i||^2 factor uses the centered keys.
    """
    if softcap is None:
        return gamma(Q, K - K.mean(dim=-2, keepdim=True), V)
    a = attention_weights(Q, K, softcap)
    o = a @ V
    Kc = K - K.mean(dim=-2, keepdim=True)
    dist2 = (V * V).sum(-1)[..., None, :] - 2 * o @ V.mT + (o * o).sum(-1)[..., :, None]
    return (Q * Q).sum(-1) * (a * (Kc * Kc).sum(-1)[..., None, :] * dist2.clamp_min(0)).sum(-1)


def oracle_subset_error(
    Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, frac: float, softcap: float | None = None
) -> torch.Tensor:
    """Mean over queries of ||o - o_T|| (T = top-ceil(frac * n) keys by mean attention): [...].

    Exactly mu_T * ||o_{T^c} - o_T||, so it is never larger than the 2 * mu_T bound, and often much smaller.
    """
    a = attention_weights(Q, K, softcap)  # [..., L, n]
    o = a @ V
    t = max(1, math.ceil(frac * K.shape[-2]))
    idx = a.mean(dim=-2).topk(t, dim=-1).indices  # [..., t]
    keep = torch.zeros_like(a[..., 0, :], dtype=torch.bool).scatter(-1, idx, True)  # [..., n]
    a_t = a * keep[..., None, :]
    o_t = (a_t @ V) / a_t.sum(-1, keepdim=True)
    return (o - o_t).norm(dim=-1).mean(dim=-1)


def abs_cosines(Q: torch.Tensor, K: torch.Tensor, center: bool = False) -> torch.Tensor:
    """|cos(q, k_i)| for every query and key: [..., L, n]. With center=True, keys are shifted by their mean first
    (softmax ignores a shift shared by all keys, so the centered angles are the ones attention depends on).

    Chen et al. (arXiv:2610.35020) assume these cosines stay in a small interval around zero; this measures it.
    """
    if center:
        K = K - K.mean(dim=-2, keepdim=True)
    Qn = Q / Q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    Kn = K / K.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return (Qn @ Kn.mT).abs()


def head_stats(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    budgets=(0.01, 0.05, 0.10, 0.25),
    iters: int = 500,
    softcap: float | None = None,
) -> dict[str, torch.Tensor]:
    """All E1 statistics for a batch of heads; each value has shape [...] (one entry per head)."""
    spread = logit_spread(Q, K)
    spread_capped = spread if softcap is None else logit_spread(Q, K, softcap)
    out = {
        "q_norm_max": _max_norm(Q),
        "k_norm_max": _max_norm(K),
        "k_norm_mean": K.norm(dim=-1).mean(dim=-1),
        "k_radius_centered": centered_radius(K, iters),
        "v_norm_max": _max_norm(V),
        "logit_spread_med": spread.median(dim=-1).values,
        "logit_spread_max": spread.amax(dim=-1),
        "logit_spread_capped_med": spread_capped.median(dim=-1).values,
        "gamma_norm_mean": gamma_normalized(Q, K, V, softcap).mean(dim=-1),
        "gamma_mean": gamma(Q, K, V, softcap).mean(dim=-1),
        "gamma_centered_mean": gamma_centered(Q, K, V, softcap).mean(dim=-1),
        "o_norm_mean": (attention_weights(Q, K, softcap) @ V).norm(dim=-1).mean(dim=-1),
    }
    for tag, center in (("raw", False), ("centered", True)):
        cos = abs_cosines(Q, K, center)  # [..., L, n]
        out[f"cos_max_{tag}"] = cos.flatten(-2).amax(dim=-1)  # worst case over all (query, key) pairs
        out[f"cos_qmax_med_{tag}"] = (
            cos.amax(dim=-1).median(dim=-1).values
        )  # typical query's best-aligned key
    out["rho_raw"] = out["q_norm_max"] * out["k_norm_max"]
    out["rho_centered"] = out["q_norm_max"] * out["k_radius_centered"]
    for f in budgets:
        out[f"mu_{f:g}"] = oracle_tail_mass(Q, K, f, softcap)
        out[f"sub_err_{f:g}"] = oracle_subset_error(Q, K, V, f, softcap)
    return out


def context_tail_mass(
    Q_ctx: torch.Tensor,
    K: torch.Tensor,
    frac: float,
    softcap: float | None = None,
    quantile: float | None = None,
) -> torch.Tensor:
    """Deployable estimate of mu_T, using only what exists when the cache is compressed.

    Q_ctx: [..., g, m, d] queries of the g query heads sharing the KV head, at the LAST m context positions
    (row j of each head is at position n - m + j); K: [..., n, d] the context keys. Each query attends causally (to
    keys at or before its own position). T = top-ceil(frac * n) keys by attention summed over those queries (as H2O
    selects); returns the mean attention mass the queries put outside T: [...]. With `quantile`, returns that quantile
    of the per-query tail masses (over all g * m queries) instead of the mean, e.g. 0.9 for the upper tail.
    """
    n, m = K.shape[-2], Q_ctx.shape[-2]
    pos = torch.arange(n - m, n, device=K.device)
    future = torch.arange(n, device=K.device)[None, :] > pos[:, None]  # [m, n]
    s = Q_ctx @ K.mT.unsqueeze(-3)  # [..., g, m, n]
    if softcap is not None:
        s = softcap * torch.tanh(s / softcap)
    s = s.masked_fill(future, float("-inf"))
    a = torch.softmax(s, dim=-1)
    t = max(1, math.ceil(frac * n))
    idx = a.sum(dim=(-3, -2)).topk(t, dim=-1).indices  # [..., t]
    kept = torch.take_along_dim(a, idx[..., None, None, :], dim=-1).sum(-1)  # [..., g, m]
    tail = 1 - kept  # [..., g, m]
    if quantile is None:
        return tail.mean(dim=(-2, -1))
    return torch.quantile(tail.flatten(-2).float(), quantile, dim=-1).to(tail.dtype)
