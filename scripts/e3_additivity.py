"""Compress every E3 head at once and measure the model-level delta-KL (additivity check + end-to-end rule test).

For each model in the E3 configs, using the heads that E3 evaluated and the 25% budget, four assignments:
    all_subset:    H2O + sinks on every head
    all_per_token: TurboQuant (2-bit V, centered, seed 0) on every head
    rule:          TurboQuant iff deployable tail mass > threshold, threshold fitted leave-one-model-out
    oracle:        per head, whichever of the two had lower single-head delta-KL (mean over sequences/seeds)
The single-head results come from the E3 outputs already in <e3-dir>. Writes <out>/<model>/seq<i>_multihead.parquet
and <out>/<model>/assignments.parquet.

    uv run python scripts/e3_additivity.py --config configs/e3_small.yaml --config configs/e3_family2.yaml
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import pandas as pd
import torch
import yaml

from kvrho.analysis import evaluate_threshold_rules, head_choice_table, load_e3
from kvrho.census import CensusConfig, load
from kvrho.compressors import H2O, TurboQuant
from kvrho.data import holdout_docs, tokenized_sequences
from kvrho.eval import multi_head_dkl

PER_TOKEN = partial(TurboQuant, b_v=2, center=True, seed=0)
SUBSET = H2O
RULE_STAT = "mu_ctx_{b:g}"


def assignments_for(
    table: pd.DataFrame, model_id: str, tau: float, sign: int, budget: float, profiles: dict | None = None
) -> pd.DataFrame:
    """Per-head method for each assignment. profiles: {name: head_choice_table built from a subset of documents};
    each adds an assignment that uses, per head, whichever method was better on those documents (a per-model
    profile; score it only on the other documents)."""
    t = table.xs(model_id, level="model").reset_index()
    use_pt = {
        "all_subset": pd.Series(False, index=t.index),
        "all_per_token": pd.Series(True, index=t.index),
        "rule": sign * (t[RULE_STAT.format(b=budget)] - tau) > 0,
        "oracle": t.dkl_per_token < t.dkl_subset,
    }
    for name, prof in (profiles or {}).items():
        p = prof.xs(model_id, level="model")
        better = (p.dkl_per_token < p.dkl_subset).reindex(list(zip(t.layer, t.kv_head, strict=True)))
        use_pt[name] = pd.Series(better.fillna(False).to_numpy(bool), index=t.index)
    rows = [
        {
            "assignment": a,
            "layer": int(r.layer),
            "kv_head": int(r.kv_head),
            "method": "tq_v2_c" if use else "h2o",
        }
        for a, mask in use_pt.items()
        for r, use in zip(t.itertuples(), mask, strict=True)
    ]
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", action="append", required=True)
    ap.add_argument("--e3-dir", default="outputs/e3")
    ap.add_argument("--out-dir", default="outputs/e3_multihead")
    ap.add_argument("--budget", type=float, default=0.25)
    ap.add_argument(
        "--n-seqs", type=int, default=None, help="override n_seqs (sequences 0..N-1) for every model"
    )
    ap.add_argument(
        "--objective",
        choices=["sum", "log"],
        default="sum",
        help="rule threshold fit: summed loss (original) or mean per-head log ratio (head-weighted)",
    )
    ap.add_argument(
        "--profiles",
        action="store_true",
        help="add per-model profile assignments built from even / odd sequences (score each on the other half)",
    )
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dkl, stats = load_e3(args.e3_dir)
    table = head_choice_table(dkl, stats, args.budget)
    rules = evaluate_threshold_rules(
        table, [RULE_STAT.format(b=args.budget)], objective=args.objective
    ).set_index("test_model")
    profiles = None
    if args.profiles:
        profiles = {
            f"profile_from_{half}": head_choice_table(
                dkl[dkl.seq_idx % 2 == parity], stats[stats.seq_idx % 2 == parity], args.budget
            )
            for half, parity in (("even", 0), ("odd", 1))
        }

    for path in args.config:
        cfg = yaml.safe_load(Path(path).read_text())
        text = cfg["eval_text"]
        docs = holdout_docs(text["n_docs"], text["min_tokens"], text.get("holdout_mod", 100))
        for mcfg in cfg["models"]:
            model_id = mcfg["id"]
            if model_id not in rules.index:
                continue
            out = Path(args.out_dir) / model_id.replace("/", "__")
            out.mkdir(parents=True, exist_ok=True)
            seq_len, n_cont = mcfg.get("seq_len", cfg["seq_len"]), cfg["n_cont"]
            n_seqs = args.n_seqs or mcfg.get("n_seqs", cfg["n_seqs"])
            todo = [i for i in range(n_seqs) if not (out / f"seq{i}_multihead.parquet").exists()]
            if not todo:
                continue
            r = rules.loc[model_id]
            sign = 1 if r.direction == "per-token if above" else -1
            assign = assignments_for(table, model_id, r.threshold, sign, args.budget, profiles)
            assign.assign(model=model_id, threshold=r.threshold, objective=args.objective).to_parquet(
                out / "assignments.parquet"
            )
            factories = {"tq_v2_c": PER_TOKEN, "h2o": SUBSET}
            spec = {
                a: {(g.layer, g.kv_head): factories[g.method] for g in grp.itertuples()}
                for a, grp in assign.groupby("assignment")
            }

            ccfg = CensusConfig(
                model_dtype=mcfg.get("model_dtype", cfg.get("model_dtype", "float32")), device=device
            )
            tok, model = load(model_id, None, ccfg)
            seqs = tokenized_sequences(tok, docs, seq_len, n_seqs)
            for i in todo:
                doc_id, ids = seqs[i]
                res = multi_head_dkl(
                    model, ids.to(device), seq_len - n_cont, spec, args.budget, cfg.get("calib_len", 256)
                )
                res["model"], res["seq_idx"], res["doc_id"] = model_id, i, doc_id
                res.to_parquet(out / f"seq{i}_multihead.parquet")
                print(
                    f"{model_id} seq{i}: "
                    + ", ".join(f"{a} {v:.2e}" for a, v in zip(res.assignment, res.dkl)),
                    flush=True,
                )
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
