"""Run the E1 census on E2 snapshots (our own 125M models), with the same protocol as E1.

    uv run python scripts/run_e2_census.py --config configs/e1.yaml \\
        --snapshots baseline=/opt/ml/input/data/baseline --snapshots qk_norm=/opt/ml/input/data/qk_norm \\
        --out-dir /opt/ml/checkpoints/outputs/e2_census

Each --snapshots NAME=DIR points at a directory of step{N}.pt files written by kvrho.train.train. Protocol settings
(seq_len, n_query, n_seqs, budgets, mmeb_iters, eval_text) come from the E1 config, so the numbers are comparable
with the Pythia/OLMo-2 census. Outputs: <out_dir>/<NAME>/step{N}.parquet (resumable), one row per
(sequence, layer, head), with model = "e2-125m-<NAME>" and step = N.
"""

from __future__ import annotations

import argparse
import re
import time
from dataclasses import fields
from pathlib import Path

import torch
import yaml
from transformers import AutoTokenizer

from kvrho.census import CensusConfig, run_census, weights_fingerprint
from kvrho.data import holdout_docs, tokenized_sequences
from kvrho.train.train import load_snapshot


def snapshot_files(directory: str | Path) -> list[tuple[int, Path]]:
    """(step, path) for every step{N}.pt in directory (searched recursively), sorted by step."""
    found = []
    for p in Path(directory).rglob("step*.pt"):
        m = re.fullmatch(r"step(\d+)\.pt", p.name)
        if m:
            found.append((int(m.group(1)), p))
    return sorted(found)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/e1.yaml", help="E1 config: protocol and eval text")
    ap.add_argument("--snapshots", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--out-dir", default="outputs/e2_census")
    args = ap.parse_args()

    cfg_all = yaml.safe_load(Path(args.config).read_text())
    known = {f.name for f in fields(CensusConfig)} - {"verify_weights", "model_dtype"}
    base = {k: v for k, v in cfg_all.items() if k in known}
    if "budgets" in base:
        base["budgets"] = tuple(base["budgets"])
    cfg = CensusConfig(**base, model_dtype="float32")
    text = cfg_all["eval_text"]

    tok = AutoTokenizer.from_pretrained("gpt2")  # the E2 tokenizer
    docs = holdout_docs(text["n_docs"], text["min_tokens"], text.get("holdout_mod", 100))
    seqs = tokenized_sequences(tok, docs, cfg.seq_len, cfg.n_seqs)

    for spec in args.snapshots:
        name, directory = spec.split("=", 1)
        snaps = snapshot_files(directory)
        print(f"{name}: {len(snaps)} snapshots in {directory}", flush=True)
        for step, path in snaps:
            out = Path(args.out_dir) / name / f"step{step}.parquet"
            if out.exists():
                continue
            t0 = time.time()
            model = load_snapshot(path, cfg.device)
            fp = weights_fingerprint(model)
            df = run_census(
                model, seqs, cfg, {"model": f"e2-125m-{name}", "revision": None, "weights_fp": fp}
            )
            df["step"], df["arm"] = step, name
            out.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(out)
            print(
                f"{name}@{step}: {len(df)} rows, median rho_centered {df.rho_centered.median():.1f}, "
                f"median logit spread {df.logit_spread_med.median():.1f} [{time.time() - t0:.0f}s]",
                flush=True,
            )
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
