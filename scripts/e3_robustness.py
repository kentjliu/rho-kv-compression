"""E3 robustness: rules scored on held-out documents, and bootstrap intervals (public models and our E2 models).

    uv run python scripts/e3_robustness.py --e3-dir outputs/aws/e3/outputs/e3 --e2-dir outputs/e3_e2

Prints markdown tables and writes them to <out>/e3_robustness.md:
  1. Leave-one-model-out rules, fitted and scored on different documents (k folds), mean and range over folds.
  2. Bootstrap 95% intervals (documents and seeds resampled) for the per-token win fraction and the gap recovered
     by the deployable tail-mass rule (leave-one-model-out over the public models).
  3. The same for our E2 models, with the rule fitted on the public models only (document folds and bootstrap).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from kvrho.analysis import bootstrap_e3, heldout_rule_eval, load_e3

RULE_STATS = ["mu_ctx_0.25", "mu_0.25", "rho_centered", "logit_spread_med", "gamma_centered_mean"]


def md(df: pd.DataFrame) -> str:
    """Markdown table (index as the first column), without the optional tabulate dependency."""
    cols = [df.index.name or "", *map(str, df.columns)]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += [
        "| " + " | ".join([str(i), *map(str, row)]) + " |" for i, row in zip(df.index, df.values, strict=True)
    ]
    return "\n".join(lines)


def short(m: str) -> str:
    return m.split("/")[-1]


def fold_table(r: pd.DataFrame) -> pd.DataFrame:
    g = r.groupby(["statistic", "test_model"]).gap_recovered
    t = (
        g.mean().round(2).astype(str)
        + " ["
        + g.min().round(2).astype(str)
        + ", "
        + g.max().round(2).astype(str)
        + "]"
    )
    t = t.unstack("test_model")
    t.columns = [short(c) for c in t.columns]
    return t.loc[[s for s in RULE_STATS if s in t.index]]


def ratio_table(r: pd.DataFrame, stat: str) -> pd.DataFrame:
    """Summed delta-KL relative to the per-head oracle (1 = oracle), per fold: the rule vs the best single method.
    More stable than gap recovered, which divides by a gap that can be tiny."""
    t = r[r.statistic == stat].copy()
    t["model"] = t.test_model.map(short)
    t["cell"] = t.loss_over_oracle.round(2).astype(str) + " vs " + t.uniform_over_oracle.round(2).astype(str)
    return t.pivot(index="fold", columns="model", values="cell")


def boot_table(b: pd.DataFrame, stat: str) -> pd.DataFrame:
    def ci(p, lo, hi, pct=False):
        f = (lambda x: f"{100 * x:.0f}%") if pct else (lambda x: f"{x:.2f}")
        return f"{f(p)} [{f(lo)}, {f(hi)}]"

    gap = f"gap_recovered_{stat}"
    rows = {
        short(r["model"]): {
            "seqs": r["n_seqs"],
            "heads where per-token wins": ci(r["per_token_win_frac"], r["win_lo"], r["win_hi"], pct=True),
            "gap recovered (tail-mass rule)": ci(r[gap], r["gap_lo"], r["gap_hi"]),
        }
        for _, r in b.iterrows()
        if pd.notna(r[gap])
    }
    return pd.DataFrame(rows).T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e3-dir", default="outputs/aws/e3/outputs/e3")
    ap.add_argument("--e2-dir", default="outputs/e3_e2")
    ap.add_argument("--out", default="outputs/analysis")
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--budget", type=float, default=0.25)
    args = ap.parse_args()
    stat = f"mu_ctx_{args.budget:g}"

    parts = []
    d1, s1 = load_e3(args.e3_dir)
    n1 = d1.groupby("model").seq_idx.nunique().to_dict()
    parts.append(f"## Public models ({', '.join(f'{short(m)}: {n} seqs' for m, n in n1.items())})\n")
    r = heldout_rule_eval(d1, s1, RULE_STATS, args.budget, k=args.folds)
    parts.append(
        f"### Gap recovered, threshold fitted on other models *and* other documents "
        f"(mean [min, max] over {args.folds} document folds)\n\n" + md(fold_table(r)) + "\n"
    )
    parts.append(
        "### Tail-mass rule vs best single method, summed delta-KL / oracle, per document fold\n\n"
        + md(ratio_table(r, stat))
        + "\n"
    )
    b = bootstrap_e3(d1, s1, stat, args.budget, n_boot=args.n_boot)
    parts.append(
        f"### Bootstrap 95% intervals ({args.n_boot} resamples of documents and seeds; same documents for fit and "
        "test, leave-one-model-out)\n\n" + md(boot_table(b, stat)) + "\n"
    )

    if args.e2_dir and Path(args.e2_dir).exists():
        d2, s2 = load_e3(args.e2_dir)
        e2_models = sorted(d2.model.unique())
        d, s = pd.concat([d1, d2], ignore_index=True), pd.concat([s1, s2], ignore_index=True)
        n2 = d2.groupby("model").seq_idx.nunique().to_dict()
        parts.append(f"## Our E2 models ({', '.join(f'{short(m)}: {n} seqs' for m, n in n2.items())})\n")
        r2 = heldout_rule_eval(d, s, RULE_STATS, args.budget, k=args.folds, test_models=e2_models)
        parts.append(
            "### Gap recovered, threshold fitted on the public models only, scored on other documents\n\n"
            + md(fold_table(r2))
            + "\n"
        )
        parts.append(
            "### Tail-mass rule vs best single method, summed delta-KL / oracle, per document fold\n\n"
            + md(ratio_table(r2, stat))
            + "\n"
        )
        b2 = bootstrap_e3(d, s, stat, args.budget, n_boot=args.n_boot, test_models=e2_models)
        parts.append(
            "### Bootstrap 95% intervals (rule fitted on the public models only)\n\n"
            + md(boot_table(b2, stat))
            + "\n"
        )

    text = "\n".join(parts)
    print(text)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "e3_robustness.md").write_text(text)


if __name__ == "__main__":
    main()
