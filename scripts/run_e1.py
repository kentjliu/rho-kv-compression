"""Run the E1 census over every (model, revision) in a config. Resumable: finished outputs are skipped.

    uv run python scripts/run_e1.py --config configs/e1_smoke.yaml
    uv run python scripts/run_e1.py --config configs/e1.yaml --only pythia-1b --purge-cache

Outputs: <out_dir>/<model_slug>/<revision>.parquet, one row per (sequence, layer, kv_head).
"""

from __future__ import annotations

import argparse
import time
from dataclasses import fields
from pathlib import Path

import torch
import yaml

from kvrho.census import CensusConfig, load, run_census, weights_fingerprint
from kvrho.data import holdout_docs, tokenized_sequences
from kvrho.storage.hub import audit_weights, purge_revision, resolve_revisions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--only", default=None, help="substring filter on model ids")
    ap.add_argument("--skip", action="append", default=[], help="skip model ids containing this (repeatable)")
    ap.add_argument("--purge-cache", action="store_true", help="delete each checkpoint after measuring it")
    ap.add_argument("--dry-run", action="store_true", help="list (model, revision) pairs and exit")
    ap.add_argument("--out-dir", default=None, help="override out_dir from the config")
    args = ap.parse_args()

    cfg_all = yaml.safe_load(Path(args.config).read_text())
    known = {f.name for f in fields(CensusConfig)}
    base = {k: v for k, v in cfg_all.items() if k in known}
    if "budgets" in base:
        base["budgets"] = tuple(base["budgets"])
    out_dir = Path(args.out_dir or cfg_all.get("out_dir", "outputs/e1"))
    text = cfg_all["eval_text"]
    docs = None

    for m in cfg_all["models"]:
        model_id = m["id"]
        if (args.only and args.only not in model_id) or any(x in model_id for x in args.skip):
            continue
        cfg = CensusConfig(**{**base, **{k: v for k, v in m.items() if k in known}})
        revisions = resolve_revisions(model_id, m.get("revisions"))
        # fingerprint -> revision, to catch checkpoints that load identical weights
        seen_fp: dict[str, str] = {}
        files: dict[str, list[str] | None] = {}
        if cfg.verify_weights and not args.dry_run:
            files, _ = audit_weights(model_id, [r for r in revisions if r])
            for r, f in files.items():
                note = f"load {f}" if f else "SKIP (no weight files unique to this revision)"
                print(f"{model_id}@{r}: {note}", flush=True)
        for rev in revisions:
            out = out_dir / model_id.replace("/", "__") / f"{rev or 'main'}.parquet"
            if args.dry_run:
                print(model_id, rev, "(done)" if out.exists() else "")
                continue
            if out.exists():
                continue
            if cfg.verify_weights and files.get(rev) is None:
                continue
            docs = docs or holdout_docs(text["n_docs"], text["min_tokens"], text.get("holdout_mod", 100))
            t0 = time.time()
            tok, model = load(model_id, rev, cfg, files.get(rev) if cfg.verify_weights else None)
            seqs = tokenized_sequences(tok, docs, cfg.seq_len, cfg.n_seqs)
            fp = weights_fingerprint(model)
            if fp in seen_fp:
                print(
                    f"WARNING: {model_id}@{rev} has the same weights as @{seen_fp[fp]} (fingerprint {fp})",
                    flush=True,
                )
            seen_fp[fp] = rev or "main"
            df = run_census(model, seqs, cfg, {"model": model_id, "revision": rev, "weights_fp": fp})
            out.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(out)
            print(
                f"{model_id}@{rev or 'main'}: {len(df)} rows, median rho_centered "
                f"{df.rho_centered.median():.1f}, median logit spread {df.logit_spread_med.median():.1f} "
                f"[{time.time() - t0:.0f}s]",
                flush=True,
            )
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if args.purge_cache:
                purge_revision(model_id, rev)


if __name__ == "__main__":
    main()
