"""Empirical check of the T1 bound (proposal): QJL key quantization, to first order,
    E||o - o_hat||^2  <=  (pi / 2m) * Gamma(q),   Gamma(q) = ||q||^2 sum_i a_i ||k_i||^2 ||v_i - o||^2,
compared with the worst-case version  (pi / 2m) * ||q||^2 max_i ||k_i||^2 max_i ||v_i - o||^2  (which reduces to
(pi / 2m) rho^2 when ||v_i - o|| <= 1).

On real heads, context-only attention (the continuation queries attending to the context keys), QJL with exact values
(b_v = 16) so the only error is the key sketch, several sketch sizes m, several seeds. Both raw and mean-centered keys.

    uv run python scripts/t1_check.py                       # 4 public E3 models, 2 documents each (CPU, ~20 min)
    uv run python scripts/t1_check.py --models Qwen/Qwen2.5-1.5B --n-docs 1

Writes outputs/analysis/t1_check.parquet (one row per model, document, head, m, keys) and t1_check.md.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from kvrho.analysis import spearman
from kvrho.capture import install
from kvrho.census import CensusConfig, load
from kvrho.compressors import QJL
from kvrho.data import holdout_docs, tokenized_sequences

MODELS = {  # id: (seq_len, n_heads_to_sample or None for all)
    "allenai/OLMo-2-0425-1B": (4096, 64),
    "Qwen/Qwen2.5-1.5B": (4096, None),
    "Qwen/Qwen2.5-3B": (4096, None),
    "EleutherAI/pythia-1.4b": (2048, 64),
}


def head_rows(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, ms, seeds) -> list[dict]:
    """Q [L, d] (scaled), K, V [n, d]. Rows for raw and centered keys at each m (mean over seeds and queries)."""
    Q, K, V = Q.double(), K.double(), V.double()
    a = torch.softmax(Q @ K.T, dim=-1)  # [L, n]
    o = a @ V  # [L, d]
    dist2 = (V * V).sum(-1)[None, :] - 2 * o @ V.T + (o * o).sum(-1)[:, None]  # ||v_i - o_l||^2, [L, n]
    dist2 = dist2.clamp_min(0)
    q2 = (Q * Q).sum(-1)  # [L]
    rows = []
    for keys in ("raw", "centered"):
        Kc = K - K.mean(0, keepdim=True) if keys == "centered" else K
        k2 = (Kc * Kc).sum(-1)  # [n]
        gamma = q2 * (a * k2[None, :] * dist2).sum(-1)  # [L]
        worst = q2 * k2.max() * dist2.max(dim=-1).values  # [L]
        for m in ms:
            mse = []
            for seed in seeds:
                comp = QJL(b_v=16, seed=seed, m=m, center=(keys == "centered"))
                st = comp.fit(K.float(), V.float())
                o_hat, _ = comp.attend_lse(st, Q.float())
                mse.append(((o_hat.double() - o) ** 2).sum(-1))  # [L]
            mse = torch.stack(mse).mean(0)  # [L], mean over seeds
            bound = math.pi / (2 * m) * gamma
            rows.append(
                {
                    "keys": keys,
                    "m": m,
                    "measured_mse": mse.mean().item(),
                    "t1_bound": bound.mean().item(),
                    "worst_case_bound": (math.pi / (2 * m) * worst).mean().item(),
                    "frac_queries_over_t1": (mse > bound).double().mean().item(),
                    "o_norm2": (o * o).sum(-1).mean().item(),
                }
            )
    return rows


def run_model(
    model_id: str, seq_len: int, n_sample: int | None, docs, n_docs: int, ms, seeds, n_cont: int
) -> list[dict]:
    tok, model = load(model_id, None, CensusConfig(model_dtype="float32", device="cpu"))
    seqs = tokenized_sequences(tok, docs, seq_len, n_docs)
    n_ctx = seq_len - n_cont
    rng = np.random.default_rng(0)
    rows = []
    tap = install(model)
    chosen: set | None = None
    for di, (doc_id, ids) in enumerate(seqs):

        def on_layer(cap, di=di):
            nonlocal chosen
            if cap.sliding_window is not None:
                return
            Q, K, V = cap.grouped(upto=n_ctx)
            for h in range(K.shape[0]):
                if chosen is not None and (cap.layer, h) not in chosen:  # noqa: B023 (set before this pass)
                    continue
                for r in head_rows(Q[h], K[h], V[h], ms, seeds):
                    rows.append({"model": model_id, "doc": di, "layer": cap.layer, "kv_head": h, **r})

        if n_sample is not None and chosen is None:  # fix the head sample from the first document's shapes
            with torch.no_grad(), tap.capturing(positions=[n_ctx]):
                model(ids[:, : n_ctx + 1])
            heads = [(layer, h) for layer, cap in tap.captures.items() for h in range(cap.k.shape[0])]
            chosen = {heads[i] for i in rng.choice(len(heads), min(n_sample, len(heads)), replace=False)}
        with torch.no_grad(), tap.capturing(positions=range(n_ctx, seq_len), callback=on_layer):
            model(ids)
        print(f"{model_id} doc {di}: {len(rows)} rows so far", flush=True)
    del model
    return rows


def summarize(df: pd.DataFrame) -> str:
    g = df.groupby(["model", "keys", "m"])
    t = pd.DataFrame(
        {
            "heads": g.size() // df.doc.nunique(),
            "median measured / T1 bound": g.apply(lambda x: np.median(x.measured_mse / x.t1_bound)).round(3),
            "max measured / T1 bound": g.apply(lambda x: (x.measured_mse / x.t1_bound).max()).round(2),
            "heads over T1 bound": g.apply(lambda x: f"{(x.measured_mse > x.t1_bound).mean():.0%}"),
            "median T1 / worst-case": g.apply(lambda x: np.median(x.t1_bound / x.worst_case_bound)).round(4),
            "Spearman(measured, T1)": g.apply(lambda x: round(spearman(x.measured_mse, x.t1_bound), 2)),
            "median relative error": g.apply(lambda x: np.median(np.sqrt(x.measured_mse / x.o_norm2))).round(
                3
            ),
        }
    )
    t.index = [f"{m.split('/')[-1]}, {k}, m={mm}" for m, k, mm in t.index]
    cols = [t.index.name or "", *t.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += [
        "| " + " | ".join([str(i), *map(str, r)]) + " |" for i, r in zip(t.index, t.values, strict=True)
    ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--n-docs", type=int, default=2)
    ap.add_argument("--ms", type=int, nargs="*", default=[32, 128, 512])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n-cont", type=int, default=128)
    ap.add_argument("--out", default="outputs/analysis")
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    docs = holdout_docs(64, 6000, 100)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for mid in args.models:
        seq_len, n_sample = MODELS.get(mid, (2048, 64))
        rows += run_model(mid, seq_len, n_sample, docs, args.n_docs, args.ms, range(args.seeds), args.n_cont)
        pd.DataFrame(rows).to_parquet(out / "t1_check.parquet")  # partial results survive a crash
    df = pd.DataFrame(rows)
    text = (
        "## T1 check: QJL key-sketch error vs the first-order bound (values exact)\n\n"
        "measured = E||o - o_hat||^2 over continuation queries and seeds, per head; T1 bound = (pi/2m) Gamma(q); "
        "worst-case = (pi/2m) ||q||^2 max||k||^2 max||v - o||^2.\n\n" + summarize(df) + "\n"
    )
    print(text)
    (out / "t1_check.md").write_text(text)


if __name__ == "__main__":
    main()
