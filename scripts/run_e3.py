"""Run E3 (per-head delta-KL + per-head predictor statistics) over the models in a config. Resumable.

    uv run python scripts/run_e3.py --config configs/e3_smoke.yaml
    uv run python scripts/run_e3.py --config configs/e3.yaml --only Llama-3.1-8B
    uv run python scripts/run_e3.py --config configs/e3_e2.yaml   # our E2 models (entries with `snapshot:`)

Outputs per (model, sequence): <out_dir>/<model_slug>/seq<i>_dkl.parquet and seq<i>_stats.parquet.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import yaml

from kvrho.data import holdout_docs, tokenized_sequences
from kvrho.e3 import build_methods, global_heads, load_model, run_sequence, select_heads


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--only", default=None, help="substring filter on model ids")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument(
        "--max-seqs", type=int, default=None, help="only sequences 0..N-1 this run (resumable later)"
    )
    ap.add_argument(
        "--n-seqs", type=int, default=None, help="override n_seqs (sequences 0..N-1) for every model"
    )
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    out_dir = Path(args.out_dir or cfg.get("out_dir", "outputs/e3"))
    device = cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    text = cfg["eval_text"]
    docs = None

    for m in cfg["models"]:
        model_id = m["id"]
        if args.only and args.only not in model_id:
            continue
        seq_len, n_cont = m.get("seq_len", cfg["seq_len"]), cfg["n_cont"]
        n_seqs = args.n_seqs or m.get("n_seqs", cfg["n_seqs"])
        slug = out_dir / model_id.replace("/", "__")
        limit = n_seqs if args.max_seqs is None else min(n_seqs, args.max_seqs)
        todo = [i for i in range(limit) if not (slug / f"seq{i}_stats.parquet").exists()]
        if not todo:
            continue

        docs = docs or holdout_docs(text["n_docs"], text["min_tokens"], text.get("holdout_mod", 100))
        tok, model = load_model(m, cfg, device)
        seqs = tokenized_sequences(tok, docs, seq_len, n_seqs)
        heads = select_heads(
            global_heads(model, seqs[0][1].to(device)),
            m.get("heads", cfg.get("heads", "all")),
            seed=cfg.get("seed", 0),
        )
        methods = build_methods(cfg["methods"], seeds=cfg.get("seeds", [0]))
        slug.mkdir(parents=True, exist_ok=True)

        for i in todo:
            doc_id, ids = seqs[i]
            t0 = time.time()
            dkl, stats = run_sequence(
                model,
                ids.to(device),
                n_cont,
                heads,
                methods,
                cfg["budgets"],
                cfg.get("calib_len", 256),
                device,
            )
            for df in (dkl, stats):
                df["model"], df["seq_idx"], df["doc_id"], df["seq_len"], df["n_cont"] = (
                    model_id,
                    i,
                    doc_id,
                    seq_len,
                    n_cont,
                )
            dkl.to_parquet(slug / f"seq{i}_dkl.parquet")
            stats.to_parquet(slug / f"seq{i}_stats.parquet")  # written last: marks the sequence done
            floor = dkl[dkl.method == "exact"].dkl.abs().max()
            print(
                f"{model_id} seq{i}: {len(heads)} heads x {len(methods)} methods x {len(cfg['budgets'])} "
                f"budgets, exact floor {floor:.1e} [{time.time() - t0:.0f}s]",
                flush=True,
            )

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
