"""Deployable per-head statistics for E3: tail mass estimated from the context's own queries.

For each model and sequence of an E3 config (same sequences as run_e3.py), run the context once, capture the queries
at the last `calib_len` context positions, and compute context_tail_mass for every KV head and budget. Writes
<out_dir>/<model>/seq<i>_ctxstats.parquet (resumable), to be joined with seq<i>_stats.parquet on (layer, kv_head).

    uv run python scripts/e3_context_stats.py --config configs/e3_small.yaml --config configs/e3_family2.yaml
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd
import torch
import yaml

from kvrho.capture import install
from kvrho.compressors import H2O
from kvrho.data import holdout_docs, tokenized_sequences
from kvrho.e3 import load_model
from kvrho.stats import context_tail_mass

ABLATION_WINDOWS = (16, 32, 64, 128, 256)  # numbers of context queries for the estimator ablation


def h2o_tail_mass(
    Q: torch.Tensor, K: torch.Tensor, frac: float, softcap: float | None = None
) -> torch.Tensor:
    """Tail mass of the m context queries outside H2O's own kept set (sinks + recent window + heavy hitters ranked by
    those queries), at a budget keeping ceil(frac * n) tokens. Q [H_kv, r, m, d] (rows at the last m context
    positions), K [H_kv, n, d]. Returns [H_kv]."""
    n, m = K.shape[-2], Q.shape[-2]
    pos = torch.arange(n - m, n, device=K.device)
    future = torch.arange(n, device=K.device)[None, :] > pos[:, None]  # [m, n]
    out = []
    for h in range(K.shape[0]):
        comp = H2O(t=max(1, math.ceil(frac * n)))
        comp.softcap = softcap
        idx = comp.select(K[h], None, Q[h])
        s = Q[h] @ K[h].T  # [r, m, n]
        if softcap is not None:
            s = softcap * torch.tanh(s / softcap)
        a = torch.softmax(s.masked_fill(future, float("-inf")), dim=-1)
        out.append((1 - a[..., idx].sum(-1)).mean())
    return torch.stack(out)


def context_stats(
    model, ids: torch.Tensor, n_ctx: int, calib_len: int, budgets, device: str, quantiles=(), ablation=False
) -> pd.DataFrame:
    tap = install(model)
    m = min(max(ABLATION_WINDOWS) if ablation else calib_len, n_ctx)
    rows = []

    def on_layer(cap):
        if cap.sliding_window is not None:
            return
        h_kv, d = cap.k.shape[0], cap.k.shape[-1]
        Q = cap.q.reshape(h_kv, cap.n_rep, m, d)  # [H_kv, r, m, d], softmax scale folded in
        K = cap.k[:, :n_ctx]
        if ablation:  # estimator ablation (separate output file): query window, and H2O's own kept set
            vals = {
                f"mu_ctx_w{w}_{b:g}": context_tail_mass(Q[..., m - min(w, m) :, :], K, b, cap.softcap)
                for b in budgets
                for w in ABLATION_WINDOWS
            }
            vals.update({f"mu_h2o_w{m}_{b:g}": h2o_tail_mass(Q, K, b, cap.softcap) for b in budgets})
        elif quantiles:  # upper-tail variants only (separate output file)
            vals = {
                f"mu_ctxq{round(100 * q)}_{b:g}": context_tail_mass(Q, K, b, cap.softcap, quantile=q)
                for b in budgets
                for q in quantiles
            }
        else:
            vals = {f"mu_ctx_{b:g}": context_tail_mass(Q, K, b, cap.softcap) for b in budgets}
        for h in range(h_kv):
            rows.append({"layer": cap.layer, "kv_head": h, **{k: v[h].item() for k, v in vals.items()}})

    with torch.no_grad(), tap.capturing(positions=range(n_ctx - m, n_ctx), device=device, callback=on_layer):
        model(ids[:, :n_ctx].to(device))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", action="append", required=True, help="E3 config(s); repeatable")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument(
        "--quantiles",
        type=float,
        nargs="*",
        default=[],
        help="instead of the mean, write these quantiles of per-query tail mass to seq<i>_ctxq.parquet",
    )
    ap.add_argument(
        "--n-seqs", type=int, default=None, help="override n_seqs (sequences 0..N-1) for every model"
    )
    ap.add_argument(
        "--ablation",
        action="store_true",
        help="estimator ablation: tail mass from the last 16..256 context queries, and on H2O's kept set "
        "(seq<i>_ctxabl.parquet)",
    )
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for path in args.config:
        cfg = yaml.safe_load(Path(path).read_text())
        out_dir = Path(args.out_dir or cfg.get("out_dir", "outputs/e3"))
        text = cfg["eval_text"]
        docs = holdout_docs(text["n_docs"], text["min_tokens"], text.get("holdout_mod", 100))
        for mcfg in cfg["models"]:
            model_id = mcfg["id"]
            seq_len, n_cont = mcfg.get("seq_len", cfg["seq_len"]), cfg["n_cont"]
            n_seqs = args.n_seqs or mcfg.get("n_seqs", cfg["n_seqs"])
            slug = out_dir / model_id.replace("/", "__")
            suffix = "ctxabl" if args.ablation else "ctxq" if args.quantiles else "ctxstats"
            todo = [i for i in range(n_seqs) if not (slug / f"seq{i}_{suffix}.parquet").exists()]
            if not todo:
                continue
            tok, model = load_model(mcfg, cfg, device)
            seqs = tokenized_sequences(tok, docs, seq_len, n_seqs)
            slug.mkdir(parents=True, exist_ok=True)
            for i in todo:
                doc_id, ids = seqs[i]
                df = context_stats(
                    model,
                    ids,
                    seq_len - n_cont,
                    cfg.get("calib_len", 256),
                    cfg["budgets"],
                    device,
                    args.quantiles,
                    args.ablation,
                )
                df["model"], df["seq_idx"], df["doc_id"] = model_id, i, doc_id
                df.to_parquet(slug / f"seq{i}_{suffix}.parquet")
                print(f"{model_id} seq{i}: {len(df)} heads", flush=True)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
