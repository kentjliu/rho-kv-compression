"""Pre-registered decision-rule variants V0-V3 (see the report's appendix on pre-registered rule variants).

    uv run python scripts/e3_rule_variants.py --e3-dir outputs/aws/e3/outputs/e3 --e2-dir outputs/aws/e3-e2/outputs/e3_e2

All variants choose TurboQuant (2-bit values) over H2O + sinks per head at the 25% budget, and are scored only on held-out
models *and* documents (2 document folds; summed single-head ΔKL / per-head oracle, lower is better):
  V0  per-token iff mean context tail mass > τ, τ fitted on summed loss / oracle per training model (original rule)
  V1  same statistic, τ fitted on the mean per-head log(chosen / oracle) ratio (head-weighted)
  V2  V0's τ divided by 2 (lean toward per-token)
  V3  V0's fitting on the 90th percentile of per-query tail mass (needs seq<i>_ctxq.parquet: e3_context_stats.py
      --quantiles 0.9)
Success criterion (fixed in advance): beat V0 in a majority of the public (model, fold) cases and on the mean over
models. E2 models are reported but not used to judge. Writes <out>/e3_rule_variants.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from kvrho.analysis import load_e3, rule_variant_eval

FACTORS = (
    1.0,
    0.85,
    0.7,
    0.5,
    0.35,
    0.2,
)  # exploratory sensitivity sweep for V2's factor (not used to judge)


def variants(budget: float, stats: pd.DataFrame) -> dict[str, dict]:
    mean, q90 = f"mu_ctx_{budget:g}", f"mu_ctxq90_{budget:g}"
    v = {
        "V0": {"stat": mean},
        "V1": {"stat": mean, "objective": "log"},
        "V2": {"stat": mean, "factor": 0.5},
    }
    if q90 in stats and stats[q90].notna().all():
        v["V3"] = {"stat": q90}
    return v


def md(df: pd.DataFrame) -> str:
    cols = [df.index.name or "", *map(str, df.columns)]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += [
        "| " + " | ".join([str(i), *map(str, r)]) + " |" for i, r in zip(df.index, df.values, strict=True)
    ]
    return "\n".join(lines)


def short(m: str) -> str:
    return m.split("/")[-1]


def case_table(r: pd.DataFrame) -> pd.DataFrame:
    t = r.pivot_table(index=["test_model", "fold"], columns="variant", values="rule_over_oracle")
    t["best single"] = r.groupby(["test_model", "fold"]).uniform_over_oracle.first()
    t.index = [f"{short(m)}, fold {f}" for m, f in t.index]
    return t


def verdicts(t: pd.DataFrame, models_of: pd.Series) -> pd.DataFrame:
    """Per variant: cases beating V0 (strictly), mean over models, cases beating the best single method."""
    per_model = t.groupby(models_of.reindex(t.index).values).mean()
    rows = {}
    for v in [c for c in t.columns if c != "best single"]:
        rows[v] = {
            "beats V0 (cases)": "—" if v == "V0" else f"{int((t[v] < t['V0'] - 1e-12).sum())}/{len(t)}",
            "ties with V0": "—" if v == "V0" else int(((t[v] - t["V0"]).abs() <= 1e-12).sum()),
            "mean over models": round(per_model[v].mean(), 2),
            "beats best single (cases)": f"{int((t[v] < t['best single']).sum())}/{len(t)}",
            "meets criterion": "—"
            if v == "V0"
            else (
                "yes"
                if (t[v] < t["V0"] - 1e-12).sum() > len(t) / 2
                and per_model[v].mean() < per_model["V0"].mean()
                else "no"
            ),
        }
    return pd.DataFrame(rows).T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e3-dir", default="outputs/aws/e3/outputs/e3")
    ap.add_argument("--e2-dir", default="outputs/aws/e3-e2/outputs/e3_e2")
    ap.add_argument("--out", default="outputs/analysis")
    ap.add_argument("--budget", type=float, default=0.25)
    args = ap.parse_args()

    d1, s1 = load_e3(args.e3_dir)
    v = variants(args.budget, s1)
    r = rule_variant_eval(d1, s1, v, args.budget)
    t = case_table(r)
    models_of = pd.Series({i: i.split(", fold")[0] for i in t.index})
    parts = [
        "## Public models (held-out models and documents; summed ΔKL / oracle)\n",
        md(t.round(2)) + "\n",
        "### Verdict (pre-registered criterion: beat V0 in a majority of cases and on the mean over models)\n",
        md(verdicts(t, models_of)) + "\n",
    ]
    if "V3" not in v:
        parts.append("V3 skipped: no 90th-percentile statistic (run e3_context_stats.py --quantiles 0.9).\n")
    rc = r.groupby("variant").right_choice.mean().round(2)
    th = r.groupby("variant").threshold.agg(["min", "max"]).round(3)
    parts.append(
        "### Right-choice rate and fitted thresholds\n\n"
        + md(pd.DataFrame({"right choice": rc, "threshold min": th["min"], "threshold max": th["max"]}))
        + "\n"
    )
    sweep = rule_variant_eval(
        d1, s1, {f"x{f:g}": {"stat": f"mu_ctx_{args.budget:g}", "factor": f} for f in FACTORS}, args.budget
    )
    sw = sweep.groupby("variant").rule_over_oracle.mean().reindex([f"x{f:g}" for f in FACTORS]).round(2)
    parts.append(
        "### Exploratory (not used to judge): V0's threshold times a factor, mean ratio over the 8 cases\n\n"
        + md(sw.rename("mean rule / oracle").to_frame())
        + "\n"
    )

    if args.e2_dir and Path(args.e2_dir).exists():
        d2, s2 = load_e3(args.e2_dir)
        d, s = pd.concat([d1, d2], ignore_index=True), pd.concat([s1, s2], ignore_index=True)
        v2 = {k: x for k, x in variants(args.budget, s).items()}  # V3 only if every model has the statistic
        r2 = rule_variant_eval(d, s, v2, args.budget, test_models=sorted(d2.model.unique()))
        parts.append(
            "## Our E2 models (rules fitted on the public models only; reported, not used to judge)\n\n"
            + md(case_table(r2).round(3))
            + "\n"
        )

    text = "\n".join(parts)
    print(text)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "e3_rule_variants.md").write_text(text)


if __name__ == "__main__":
    main()
