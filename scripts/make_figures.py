"""Figures for the presentation and final report (E2 training, E3 rules, H2O failures).

    uv run python scripts/make_figures.py   # -> reports/figures/final/*.png and *.pdf

Light-mode static figures. Categorical colors follow a fixed order (validated palette: blue, orange, aqua, yellow);
identity is never color alone (line style / direct labels / legends).
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from kvrho.analysis import (
    calibrated_choice_eval,
    load_e1,
    load_e3,
    load_multihead,
    rule_variant_eval,
    winner_table,
)

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def short(m: str) -> str:
    return m.split("/")[-1].replace("-0425", "")


def save(fig, out: Path, name: str):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", out / f"{name}.png")


def e2_training(census_dir: Path, out: Path):
    df = pd.concat(pd.read_parquet(f) for f in glob.glob(str(census_dir / "*" / "*.parquet")))
    runs = [  # (arm, label, color, linestyle)
        ("baseline", "Baseline, lr 6e-4", BLUE, "-"),
        ("qk_norm", "QK-norm, lr 6e-4", ORANGE, "-"),
        ("baseline_lr3e-3", "Baseline, lr 3e-3", BLUE, "--"),
        ("qk_norm_lr3e-3", "QK-norm, lr 3e-3", ORANGE, "--"),
        ("qk_norm_fixed", "QK-norm, fixed gain (ρ ≤ 8), lr 6e-4", AQUA, "-"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
    for ax, col, title in (
        (axes[0], "rho_centered", "Median centered ρ"),
        (axes[1], "logit_spread_med", "Median score spread (max − min)"),
    ):
        for arm, label, color, ls in runs:
            t = df[df.arm == arm].groupby("step")[col].median()
            ax.plot(t.index + 1, t.values, color=color, ls=ls, marker="o", ms=4, label=label)
        ax.set_xscale("log")
        ax.set_xlabel("Training step + 1")
        ax.set_title(title, loc="left")
    axes[0].axvline(701, color=INK2, lw=1, ls=":")
    axes[0].text(701 * 1.12, 4.0, "warmup\nends", color=INK2, fontsize=8, va="bottom")
    axes[0].legend(loc="upper left", fontsize=9)
    fig.suptitle(
        "Learned-gain QK-norm lowers ρ but not the score spread; capping ρ at 8 (fixed gain) narrows it too",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    fig.tight_layout()
    save(fig, out, "e2_rho_and_spread_over_training")


def e3_winner_vs_tailmass(d: pd.DataFrame, s: pd.DataFrame, out: Path, threshold: float):
    w = winner_table(d, s, 0.25)
    models = sorted(w.model.unique(), key=short)
    fig, axes = plt.subplots(1, len(models), figsize=(12, 3.4), sharey=True)
    for ax, m in zip(axes, models, strict=True):
        g = w[w.model == m]
        ax.scatter(
            g["mu_ctx_0.25"], g.log_ratio, s=14, color=BLUE, alpha=0.75, edgecolor="white", linewidth=0.5
        )
        ax.axhline(0, color=INK2, lw=1)
        ax.axvline(threshold, color=ORANGE, lw=1.5, ls="--")
        ax.set_title(short(m), loc="left")
        ax.set_xlabel("Context tail mass (25% kept)")
    axes[0].set_ylabel("log10(per-token ΔKL / subset ΔKL)\n< 0: per-token wins")
    axes[-1].text(
        threshold * 1.08,
        axes[-1].get_ylim()[1] * 0.9,
        f"threshold ≈ {threshold:.2f}",
        color=ORANGE,
        fontsize=8,
    )
    fig.suptitle(
        "Heads with more attention outside the kept quarter favor per-token compression", x=0.01, ha="left"
    )
    fig.tight_layout()
    save(fig, out, "e3_winner_vs_tailmass")


def e3_rules(d: pd.DataFrame, s: pd.DataFrame, out: Path):
    variants = {"V0": {"stat": "mu_ctx_0.25"}, "V1": {"stat": "mu_ctx_0.25", "objective": "log"}}
    rv = rule_variant_eval(d, s, variants)
    bars = {"Best single method": rv.groupby(["test_model", "fold"]).uniform_over_oracle.first().mean()}
    bars["Tail-mass rule (original fit)"] = rv[rv.variant == "V0"].rule_over_oracle.mean()
    bars["Tail-mass rule (head-weighted fit)"] = rv[rv.variant == "V1"].rule_over_oracle.mean()
    for n, label in (
        (1, "Per-model profile, 1 doc"),
        (2, "Per-model profile, 2 docs"),
        (None, "Per-model profile, 6 docs"),
    ):
        bars[label] = calibrated_choice_eval(d, s, 0.25, n_calib=n).calibrated_over_oracle.mean()
    labels, vals = list(bars)[::-1], list(bars.values())[::-1]
    colors = [AQUA if "profile" in lab else BLUE if "rule" in lab else INK2 for lab in labels]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.barh(labels, vals, color=colors, height=0.6)
    for y, v in enumerate(vals):
        ax.text(v + 0.03, y, f"{v:.2f}×", va="center", color=INK, fontsize=9)
    ax.axvline(1, color=INK2, lw=1)
    ax.text(1.02, -0.85, "oracle = 1", color=INK2, fontsize=8)
    ax.set_xlim(0, max(vals) * 1.15)
    ax.set_ylim(-1, len(vals) - 0.4)
    ax.set_xlabel("Summed ΔKL relative to the per-head oracle (lower is better)")
    ax.grid(axis="y", visible=False)
    ax.set_title(
        "Held-out documents and models, 4 public models × 2 folds",
        loc="left",
        fontsize=10,
        fontweight="normal",
    )
    fig.suptitle("A short per-model profile beats the cross-model tail-mass rules", x=0.01, ha="left")
    fig.tight_layout()
    save(fig, out, "e3_rules_vs_calibration")


def joint_test(mh_v0: Path, mh_v1: Path, out: Path):
    """Joint compression (every evaluated head at once): model-level KL relative to the oracle assignment."""
    r0, _ = load_multihead(mh_v0)
    r1, _ = load_multihead(mh_v1)
    w0 = r0.pivot_table(index=["model", "seq_idx"], columns="assignment", values="dkl")
    w = r1.pivot_table(index=["model", "seq_idx"], columns="assignment", values="dkl")
    w["rule_v0"] = w0["rule"].reindex(w.index)
    odd = w.index.get_level_values("seq_idx") % 2 == 1  # each sequence uses the profile from the other half
    w["profile"] = np.where(odd, w.profile_from_even, w.profile_from_odd)
    m = w.groupby(level="model").mean()
    m["best_single"] = m[["all_subset", "all_per_token"]].min(axis=1)
    rel = m[["best_single", "rule_v0", "rule", "profile"]].div(m.oracle, axis=0)
    rel.index = [short(i) for i in rel.index]
    rel = rel.sort_index()
    rel.loc["Mean"] = rel.mean()
    series = [
        ("best_single", "Best single method", INK2),
        ("rule_v0", "Tail-mass rule (original fit)", BLUE),
        ("rule", "Tail-mass rule (head-weighted fit)", ORANGE),
        ("profile", "Per-model profile (other half of documents)", AQUA),
    ]
    fig, ax = plt.subplots(figsize=(9, 3.9))
    x = np.arange(len(rel))
    width = 0.2
    for i, (col, label, color) in enumerate(series):
        pos = x + (i - 1.5) * width
        ax.bar(pos, rel[col], width * 0.92, color=color, label=label)
        if col != "best_single":
            for xi, v in zip(pos, rel[col], strict=True):
                ax.text(xi, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.axhline(1, color=INK2, lw=1)
    ax.set_xlim(-0.95, len(rel) - 0.5)
    ax.text(-0.9, 1.06, "oracle = 1", color=INK2, fontsize=8, ha="left", va="bottom")
    ax.set_xticks(x, rel.index)
    ax.set_ylabel("Model-level KL / oracle\n(lower is better)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.set_ylim(0, rel.to_numpy().max() * 1.25)
    ax.set_title(
        "Every evaluated head compressed at once, 12 sequences per model",
        loc="left",
        fontsize=10,
        fontweight="normal",
    )
    fig.suptitle(
        "Compressing all heads together: both the rules and a per-model profile beat a single method",
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    save(fig, out, "e3_joint_test")


def h2o_concentration(d: pd.DataFrame, out: Path, n_max: int = 15):
    h = d[(d.budget_frac == 0.25) & (d.method == "h2o")]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for m, color in zip(sorted(h.model.unique(), key=short), (BLUE, ORANGE, AQUA, YELLOW), strict=False):
        per_head = h[h.model == m].groupby(["layer", "kv_head"]).dkl.sum().sort_values(ascending=False)
        share = np.cumsum(per_head.values) / per_head.sum()
        x = np.arange(1, n_max + 1)
        ax.plot(
            x, 100 * share[:n_max], color=color, marker="o", ms=4, label=f"{short(m)} ({len(per_head)} heads)"
        )
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xticks(range(1, n_max + 1, 2))
    ax.set_xlim(0.5, n_max + 0.5)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Number of worst heads (sorted by H2O ΔKL)")
    ax.set_ylabel("% of all-H2O total ΔKL")
    fig.suptitle("A handful of heads carry most of H2O's error", x=0.01, ha="left")
    fig.tight_layout()
    save(fig, out, "h2o_error_concentration")


E2_TOKENS_PER_STEP = 524_288  # 256 sequences x 2048 tokens


def e2_vs_public(e1_dir: Path, census_dir: Path, out: Path):
    """Median centered rho vs tokens seen: our E2 runs on top of the public checkpoints (E1), split by QK-norm."""
    e1 = load_e1(e1_dir)
    olmo = e1.model.str.contains("OLMo")
    e1.loc[olmo, "tokens_seen"] = (
        e1.loc[olmo, "revision"].str.extract(r"tokens(\d+)B", expand=False).astype(float) * 1e9
    )
    pub = e1[e1.tokens_seen > 0].groupby(["model", "tokens_seen"]).rho_centered.median().reset_index()
    e2 = pd.concat(pd.read_parquet(f) for f in glob.glob(str(census_dir / "*" / "*.parquet")))
    e2 = e2[e2.step > 0].groupby(["arm", "step"]).rho_centered.median().reset_index()
    e2["tokens_seen"] = e2.step * E2_TOKENS_PER_STEP

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    panels = [
        (
            axes[0],
            "No QK-norm",
            "pythia",
            [("baseline", "-"), ("baseline_lr3e-3", "--")],
            BLUE,
            "Our 125M baseline",
        ),
        (
            axes[1],
            "With QK-norm",
            "OLMo",
            [("qk_norm", "-"), ("qk_norm_lr3e-3", "--")],
            ORANGE,
            "Our 125M QK-norm",
        ),
    ]
    for ax, title, family, arms, color, ours in panels:
        fam = pub[pub.model.str.contains(family)]
        for m, g in fam.groupby("model"):
            g = g.sort_values("tokens_seen")
            ax.plot(g.tokens_seen, g.rho_centered, color="#b5b3ad", lw=1.3, marker="o", ms=2.5)
            if family == "OLMo" or any(sz in m for sz in ("-70m", "-160m", "-6.9b")):
                nudge = {"OLMo-2-1B": 1.12, "OLMo-2-1124-7B": 0.89}.get(
                    short(m), 1.0
                )  # separate close end labels
                ax.text(
                    g.tokens_seen.iloc[-1] * 1.25,
                    g.rho_centered.iloc[-1] * nudge,
                    short(m).replace("-1124", ""),
                    color=INK2,
                    fontsize=7.5,
                    va="center",
                )
        for arm, ls in arms:
            g = e2[e2.arm == arm].sort_values("tokens_seen")
            lr = "lr 3e-3" if "3e-3" in arm else "lr 6e-4"
            ax.plot(
                g.tokens_seen, g.rho_centered, color=color, ls=ls, marker="o", ms=3.5, label=f"{ours}, {lr}"
            )
        ax.plot(
            [],
            [],
            color="#b5b3ad",
            lw=1.3,
            label="Pythia 70M–6.9B" if family == "pythia" else "OLMo-2 1B, 7B",
        )
        ax.axvline(2.5e9, color=INK2, lw=1, ls=":")
        ax.text(2.5e9 * 1.15, 3.0, "end of our runs\n(2.5B tokens)", color=INK2, fontsize=7.5, va="top")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Tokens seen")
        ax.set_title(title, loc="left")
        ax.legend(loc="upper left", fontsize=8)
    axes[0].set_ylabel("Median centered ρ")
    axes[0].set_xlim(right=pub.tokens_seen.max() * 6)
    fig.suptitle(
        "At matched tokens our runs track the public models; the E1 gap opens later in training",
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    save(fig, out, "e2_vs_public_rho_over_tokens")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1-dir", default="outputs/aws/e1/outputs/e1")
    ap.add_argument("--e3-dir", default="outputs/aws/e3/outputs/e3")
    ap.add_argument("--census-dir", default="outputs/e2_census")
    ap.add_argument("--out", default="reports/figures/final")
    ap.add_argument("--mh-v0", default="outputs/aws/e3/outputs/e3_multihead_12")
    ap.add_argument("--mh-v1", default="outputs/aws/e3/outputs/e3_multihead_12_v1")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    d, s = load_e3(args.e3_dir)
    e2_training(Path(args.census_dir), out)
    e2_vs_public(Path(args.e1_dir), Path(args.census_dir), out)
    e3_winner_vs_tailmass(d, s, out, threshold=0.125)
    e3_rules(d, s, out)
    h2o_concentration(d, out)
    joint_test(Path(args.mh_v0), Path(args.mh_v1), out)


if __name__ == "__main__":
    main()
