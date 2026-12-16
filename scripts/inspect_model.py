"""Smoke test on a real checkpoint: passthrough equivalence, then per-head rho and Gamma.

Protocol (matches E3's prefill-then-continuation): keys/values of the first n_ctx tokens form the cache;
queries come from the next `n_query` positions.

    uv run python scripts/inspect_model.py --model EleutherAI/pythia-160m --seq 1024
"""

from __future__ import annotations

import argparse

import pandas as pd
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from kvrho.capture import install
from kvrho.stats import centered_rho, gamma_normalized, logit_spread, raw_rho


def sample_text(tokenizer, seq: int) -> torch.Tensor:
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tokenizer("\n".join(ds["text"]), return_tensors="pt").input_ids[:, :seq]
    assert ids.shape[1] == seq, "not enough text"
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-160m")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--n-query", type=int, default=32)
    ap.add_argument("--out", default=None, help="optional parquet path")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, attn_implementation="sdpa", dtype=torch.float32
    ).eval()
    ids = sample_text(tok, args.seq)
    n_ctx = args.seq - args.n_query

    with torch.no_grad():
        ref = model(ids).logits
        tap = install(model)
        with tap.capturing(positions=range(n_ctx, args.seq)):
            out = model(ids).logits
    print(f"passthrough max |dlogit| = {(out - ref).abs().max().item():.2e}")

    rows = []
    for layer, cap in sorted(tap.captures.items()):
        if cap.sliding_window is not None:
            continue  # only global layers keep a long cache
        for h in range(cap.k.shape[0]):
            Q, K, V = cap.head(h, upto=n_ctx)
            rows.append(
                {
                    "model": args.model,
                    "revision": args.revision,
                    "layer": layer,
                    "kv_head": h,
                    "n_ctx": n_ctx,
                    "rho_raw": raw_rho(Q, K).item(),
                    "rho_centered": centered_rho(Q, K).item(),
                    "logit_spread": logit_spread(Q, K).median().item(),
                    "gamma_norm": gamma_normalized(Q, K, V).mean().item(),
                    "v_norm_max": V.norm(dim=-1).max().item(),
                }
            )
    df = pd.DataFrame(rows)
    df["sqrt_gamma_over_rho_raw"] = df.gamma_norm.pow(0.5) / df.rho_raw

    pd.set_option("display.width", 140)
    print(
        df.groupby("layer")[["rho_raw", "rho_centered", "logit_spread", "sqrt_gamma_over_rho_raw"]]
        .median()
        .round(3)
        .to_string()
    )
    print("\nall heads (median):")
    print(
        df[["rho_raw", "rho_centered", "logit_spread", "sqrt_gamma_over_rho_raw", "v_norm_max"]]
        .median()
        .round(3)
        .to_string()
    )
    if args.out:
        df.to_parquet(args.out)


if __name__ == "__main__":
    main()
