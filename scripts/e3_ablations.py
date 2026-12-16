"""E3 ablations: tail-mass estimator, key centering, larger budgets. Writes outputs/analysis/e3_ablations.md.

    uv run python scripts/e3_ablations.py --root outputs/aws/e3/outputs

Inputs (all from the 12-sequence public-model runs; same documents, heads, and seeds as outputs/e3):
  <root>/e3            main E3 run, plus seq<i>_ctxabl.parquet (e3_context_stats.py --ablation)
  <root>/e3_centering  QJL / TurboQuant with raw keys at 25% (configs/e3_centering.yaml)
  <root>/e3_budgets    TurboQuant (2/4/8-bit values) vs H2O at 37.5% and 50% (configs/e3_budgets.yaml)
Rules are always scored on held-out models and documents (rule_variant_eval, 2 document folds).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from kvrho.analysis import load_e3, rule_variant_eval, spearman

WINDOWS = (16, 32, 64, 128, 256)


def md(df: pd.DataFrame) -> str:
    cols = [df.index.name or "", *map(str, df.columns)]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += [
        "| " + " | ".join([str(i), *map(str, r)]) + " |" for i, r in zip(df.index, df.values, strict=True)
    ]
    return "\n".join(lines)


def short(m: str) -> str:
    return m.split("/")[-1].replace("-0425", "")


def per_head(dkl: pd.DataFrame, budget: float) -> pd.DataFrame:
    """Mean delta-KL over documents and seeds, one column per method: index (model, layer, kv_head)."""
    d = dkl[(dkl.budget_frac == budget) & dkl.dkl.notna()]
    return d.groupby(["model", "layer", "kv_head", "method"]).dkl.mean().unstack("method")


def estimator_ablation(d: pd.DataFrame, s: pd.DataFrame) -> str:
    stats = [f"mu_ctx_w{w}_0.25" for w in WINDOWS] + ["mu_h2o_w256_0.25"]
    labels = {f"mu_ctx_w{w}_0.25": f"top quarter, last {w} queries" for w in WINDOWS}
    labels["mu_h2o_w256_0.25"] = "H2O's kept set, last 256 queries"
    ph = per_head(d, 0.25)
    lr = np.log10(ph.tq_v2_c / ph.h2o)  # < 0: per-token wins
    sm = s.groupby(["model", "layer", "kv_head"])[stats].mean()
    variants = {}
    for st in stats:
        variants[f"{st}|V0"] = {"stat": st}
        variants[f"{st}|V1"] = {"stat": st, "objective": "log"}
    r = rule_variant_eval(d, s, variants, 0.25)
    r["stat"], r["fit"] = r.variant.str.split("|").str[0], r.variant.str.split("|").str[1]
    rows = {}
    for st in stats:
        sp = [spearman(sm.loc[m, st], lr.loc[m]) for m in sm.index.get_level_values("model").unique()]
        rr = r[r.stat == st]
        rows[labels[st]] = {
            "Spearman with winner (range over models)": f"{min(sp):+.2f} to {max(sp):+.2f}",
            "V0 rule / oracle (mean of 8)": round(rr[rr.fit == "V0"].rule_over_oracle.mean(), 2),
            "V1 rule / oracle (mean of 8)": round(rr[rr.fit == "V1"].rule_over_oracle.mean(), 2),
            "V1 right choice": f"{rr[rr.fit == 'V1'].right_choice.mean():.0%}",
            "V1 threshold range": f"{rr[rr.fit == 'V1'].threshold.min():.3f}–{rr[rr.fit == 'V1'].threshold.max():.3f}",
        }
    best_single = r.groupby(["test_model", "fold"]).uniform_over_oracle.first().mean()
    return (
        "## 1. Tail-mass estimator: how many context queries, and which kept set?\n\n"
        "Rules fitted on 3 models and 6 documents, scored on the 4th model's other 6 documents (8 cases); TurboQuant "
        f"(2-bit values) vs H2O at 25%. Best single method: {best_single:.2f}× oracle.\n\n"
        + md(pd.DataFrame(rows).T)
        + "\n"
    )


def centering_ablation(d: pd.DataFrame, dc: pd.DataFrame) -> str:
    ph = per_head(d, 0.25).join(per_head(dc, 0.25).drop(columns="exact"))
    pairs = [
        ("qjl_v4_c", "qjl_v4_raw", "QJL, 4-bit values"),
        ("tq_v2_c", "tq_v2_raw", "TurboQuant, 2-bit values"),
        ("tq_v4_c", "tq_v4_raw", "TurboQuant, 4-bit values"),
    ]
    rows = {}
    for c, r, label in pairs:
        ratio = (ph[r] / ph[c]).groupby(level="model")
        rows[label] = {short(m): f"{g.median():.2f}× ({(g > 1).mean():.0%})" for m, g in ratio}
    t = pd.DataFrame(rows).T
    sub = ph[["h2o", "uniform", "coreset_kh"]].min(axis=1)
    wins_c = (ph[["qjl_v4_c", "tq_v2_c", "tq_v4_c"]].min(axis=1) < sub).groupby(level="model").sum()
    wins_r = (ph[["qjl_v4_raw", "tq_v2_raw", "tq_v4_raw"]].min(axis=1) < sub).groupby(level="model").sum()
    n = ph.groupby(level="model").size()
    w = pd.DataFrame(
        {
            "centered keys": wins_c.astype(str) + "/" + n.astype(str),
            "raw keys": wins_r.astype(str) + "/" + n.astype(str),
        }
    )
    w.index = [short(i) for i in w.index]
    return (
        "## 2. Key centering (25% budget)\n\n"
        "Median over heads of (raw-key error / centered-key error), paired per head (mean over documents and seeds); "
        "in parentheses, the share of heads where centering helps.\n\n" + md(t) + "\n\n"
        "Heads where the best per-token method beats the best deployable subset method (H2O, random, coreset):\n\n"
        + md(w)
        + "\n"
    )


def budget_ablation(d: pd.DataFrame, s: pd.DataFrame, db: pd.DataFrame, sb: pd.DataFrame) -> str:
    out = ["## 3. Larger budgets\n"]
    rows = {}
    configs = ["tq_v2_c", "tq_v4_c", "tq_v8_c"]
    for b, dd in ((0.25, d), (0.375, db), (0.5, db)):
        ph = per_head(dd, b)
        have = [c for c in configs if c in ph]
        best = ph[have].min(axis=1)
        win = (best < ph.h2o).groupby(level="model")
        rows[f"{b:.1%}"] = {
            **{f"per-token wins, {short(m)}": f"{int(g.sum())}/{len(g)}" for m, g in win},
            "best TurboQuant config (most heads)": ph[have].idxmin(axis=1).value_counts().idxmax(),
            "median TurboQuant / H2O error (best config)": round(float((best / ph.h2o).median()), 2),
        }
    out.append(
        "Per-token = best of the TurboQuant configurations run at that budget (25%: 2- and 4-bit values; "
        "37.5% and 50%: 2-, 4-, 8-bit values) vs H2O.\n\n" + md(pd.DataFrame(rows).T) + "\n"
    )
    # rule at each larger budget: per-token method fixed in advance as the config that wins the most heads there
    rule_rows = {}
    for b in (0.375, 0.5):
        ph = per_head(db, b)
        pt = ph[[c for c in configs if c in ph]].idxmin(axis=1).value_counts().idxmax()
        stat = f"mu_ctx_{b:g}"
        if stat not in sb:
            continue
        r = rule_variant_eval(
            db, sb, {"V0": {"stat": stat}, "V1": {"stat": stat, "objective": "log"}}, b, per_token=pt
        )
        single = r.groupby(["test_model", "fold"]).uniform_over_oracle.first()
        for v in ("V0", "V1"):
            rv = r[r.variant == v]
            rule_rows[f"{b:.1%}, {v}"] = {
                "per-token method": pt,
                "rule / oracle (mean of 8)": round(rv.rule_over_oracle.mean(), 2),
                "best single / oracle": round(single.mean(), 2),
                "beats best single (cases)": f"{int((rv.rule_over_oracle.values < single.values).sum())}/{len(rv)}",
                "right choice": f"{rv.right_choice.mean():.0%}",
                "threshold range": f"{rv.threshold.min():.3f}–{rv.threshold.max():.3f}",
            }
    out.append(
        "Tail-mass rule at each budget (statistic at that budget's kept fraction; held-out models and documents):\n\n"
        + md(pd.DataFrame(rule_rows).T)
        + "\n"
    )
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/aws/e3/outputs")
    ap.add_argument("--out", default="outputs/analysis")
    args = ap.parse_args()
    root = Path(args.root)
    d, s = load_e3(root / "e3")
    dc, _ = load_e3(root / "e3_centering")
    db, sb = load_e3(root / "e3_budgets")
    text = "\n".join([estimator_ablation(d, s), centering_ablation(d, dc), budget_ablation(d, s, db, sb)])
    print(text)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "e3_ablations.md").write_text(text)


if __name__ == "__main__":
    main()
