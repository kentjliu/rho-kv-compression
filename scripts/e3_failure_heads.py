"""Where H2O fails, and whether per-model calibration avoids it.

    uv run python scripts/e3_failure_heads.py --e3-dir outputs/aws/e3/outputs/e3 --e2-dir outputs/e3_e2

Writes <out>/e3_failure_heads.md with:
  1. Concentration and persistence of H2O's errors across heads and documents (per model).
  2. The worst heads vs the rest: H2O error relative to the top-k oracle (wrong tokens kept?) and to TurboQuant,
     and their tail mass and rho.
  3. Per-model calibration (choose each head's method from measured results on 1, 2, or 6 calibration documents)
     vs the cross-model tail-mass rules V0 and V1, on held-out documents.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from kvrho.analysis import (
    calibrated_choice_eval,
    load_e3,
    rule_variant_eval,
    subset_failure_profile,
)


def md(df: pd.DataFrame) -> str:
    cols = [df.index.name or "", *map(str, df.columns)]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += [
        "| " + " | ".join([str(i), *map(str, r)]) + " |" for i, r in zip(df.index, df.values, strict=True)
    ]
    return "\n".join(lines)


def short(m: str) -> str:
    return m.split("/")[-1]


def worst_vs_rest(dkl: pd.DataFrame, stats: pd.DataFrame, budget: float, n: int = 5) -> pd.DataFrame:
    d = dkl[(dkl.budget_frac == budget) & dkl.method.isin(["h2o", "tq_v2_c", "topk_oracle"])]
    w = d.groupby(["model", "layer", "kv_head", "method"]).dkl.mean().unstack("method")
    cols = [f"mu_ctx_{budget:g}", "rho_centered"]
    t = w.join(stats.groupby(["model", "layer", "kv_head"])[cols].mean())
    t["h2o / top-k oracle"] = t.h2o / t.topk_oracle
    t["h2o / TurboQuant"] = t.h2o / t.tq_v2_c
    rows = {}
    for m, g in t.groupby(level="model"):
        worst = g.nlargest(n, "h2o")
        rest = g.drop(worst.index)
        for label, part in ((f"worst {n}", worst), ("others", rest)):
            med = part[["h2o / top-k oracle", "h2o / TurboQuant", *cols]].median()
            rows[f"{short(m)}, {label}"] = med.round(2)
    return pd.DataFrame(rows).T.rename(
        columns={f"mu_ctx_{budget:g}": "context tail mass", "rho_centered": "centered rho"}
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e3-dir", default="outputs/aws/e3/outputs/e3")
    ap.add_argument("--e2-dir", default="outputs/e3_e2")
    ap.add_argument("--out", default="outputs/analysis")
    ap.add_argument("--budget", type=float, default=0.25)
    args = ap.parse_args()
    stat = f"mu_ctx_{args.budget:g}"

    d1, s1 = load_e3(args.e3_dir)
    parts = ["## Public models\n"]
    prof = subset_failure_profile(d1, args.budget).set_index("model")
    prof.index = prof.index.map(short)
    prof["top_share"] = (100 * prof.top_share).round(0).astype(int).astype(str) + "%"
    prof["top5_overlap"] = (100 * prof.top5_overlap).round(0).astype(int).astype(str) + "%"
    prof["persistence"] = prof.persistence.round(2)
    parts.append(
        "### H2O's errors: concentrated in a few heads, and the same heads on every document\n\n"
        "top_share: share of all-H2O total ΔKL from the 3 worst heads; persistence: Spearman of per-head H2O ΔKL "
        "between even and odd documents; top5_overlap: share of each document's 5 worst heads that are among the "
        "model's 5 worst overall.\n\n" + md(prof) + "\n"
    )
    parts.append(
        "### The worst heads vs the rest (medians)\n\n"
        "H2O / top-k oracle ≫ the rest means H2O keeps the wrong tokens there: the oracle, which keeps the tokens "
        "future queries attend to, does far better.\n\n" + md(worst_vs_rest(d1, s1, args.budget)) + "\n"
    )

    variants = {"V0": {"stat": stat}, "V1": {"stat": stat, "objective": "log"}}
    rv = rule_variant_eval(d1, s1, variants, args.budget)
    rv["model"] = rv.test_model.map(short)
    t = rv.pivot_table(index=["model", "fold"], columns="variant", values="rule_over_oracle")
    t.insert(0, "best single", rv.groupby(["model", "fold"]).uniform_over_oracle.first())
    for n in (1, 2, None):
        c = calibrated_choice_eval(d1, s1, args.budget, n_calib=n)
        c["model"] = c.model.map(short)
        t[f"calibrated, {n or 6} doc{'s' if n != 1 else ''}"] = c.set_index(
            ["model", "fold"]
        ).calibrated_over_oracle
    t.loc[("mean", ""), :] = t.mean()
    t.index = [f"{m}, fold {f}" if f != "" else "mean" for m, f in t.index]
    parts.append(
        "### Per-model calibration vs cross-model rules (held-out documents; summed ΔKL / oracle, lower is better)\n\n"
        "Calibrated: each head uses whichever method had lower ΔKL on the model's calibration documents (needs an "
        "offline profiling pass on that model). V0/V1: tail-mass threshold fitted on the other models.\n\n"
        + md(t.round(2))
        + "\n"
    )

    if args.e2_dir and Path(args.e2_dir).exists():
        d2, s2 = load_e3(args.e2_dir)
        prof2 = subset_failure_profile(d2, args.budget).set_index("model")[["top_share", "persistence"]]
        c2 = (
            calibrated_choice_eval(d2, s2, args.budget)
            .groupby("model")[["calibrated_over_oracle", "uniform_over_oracle"]]
            .mean()
        )
        e2 = prof2.join(c2).round(2)
        parts.append(
            "## Our E2 models\n\n"
            + md(
                e2.rename(
                    columns={
                        "calibrated_over_oracle": "calibrated (6 docs) / oracle",
                        "uniform_over_oracle": "best single / oracle",
                    }
                )
            )
            + "\n"
        )

    text = "\n".join(parts)
    print(text)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "e3_failure_heads.md").write_text(text)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
