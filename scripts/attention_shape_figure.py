"""Peaked vs diffuse attention in two real heads: the presentation's intuition slide for tail mass.

    uv run python scripts/attention_shape_figure.py   # -> reports/figures/final/attention_peaked_vs_flat.{png,pdf}

Recomputes the mean attention of the 128 evaluation queries over the context for two OLMo-2-1B heads on E3
sequence 0 (CPU, about a minute; the model and held-out documents must be in the local caches), checks the
recomputed tail mass against the stored E3 statistics, and plots attention by context position in bins of 64
tokens, split into the kept top 25% of tokens and the discarded tail. The heads are the extremes of the
TurboQuant-vs-H2O delta-KL ratio among OLMo-2-1B's E3 heads (layer 8 head 7: TurboQuant wins; layer 13 head 7:
H2O wins).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from kvrho.capture import install
from kvrho.data import holdout_docs, tokenized_sequences
from kvrho.e3 import load_model
from kvrho.stats import attention_weights

BLUE, ORANGE = "#2a78d6", "#eb6834"  # validated pair (same palette as make_figures.py)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BUDGET, BIN = 0.25, 64
# (key, layer, kv_head, title, verdict); KL ratios: tq_v2_c vs h2o at 25%, mean over 12 sequences and seeds
HEADS = [
    ("flat", 8, 7, "Layer 8, head 7: diffuse", "TurboQuant wins (11× lower KL)"),
    ("peaked", 13, 7, "Layer 13, head 7: peaked", "H2O wins (~600× lower KL)"),
]


def mean_attention(config: str, e3_dir: Path, seq: int) -> tuple[dict[str, np.ndarray], int]:
    cfg = yaml.safe_load(Path(config).read_text())
    m = next(m for m in cfg["models"] if "OLMo" in m["id"])
    t = cfg["eval_text"]
    docs = holdout_docs(t["n_docs"], t["min_tokens"], t.get("holdout_mod", 100))
    tok, model = load_model(m, cfg, "cpu")
    seq_len = m.get("seq_len", cfg["seq_len"])
    doc_id, ids = tokenized_sequences(tok, docs, seq_len, seq + 1)[seq]
    n_ctx = seq_len - cfg["n_cont"]
    tap = install(model)
    with torch.no_grad(), tap.capturing(positions=range(n_ctx, seq_len), layers=[h[1] for h in HEADS]):
        model(ids)
    stats = pd.read_parquet(e3_dir / m["id"].replace("/", "__") / f"seq{seq}_stats.parquet")
    assert stats.doc_id.iloc[0] == doc_id, "sequence does not match the stored E3 run"
    out = {}
    for key, layer, h, *_ in HEADS:
        Q, K, _ = tap.captures[layer].head(h, upto=n_ctx)
        a = attention_weights(Q, K).mean(0).double().numpy()
        mu = 1 - np.sort(a)[::-1][: int(np.ceil(BUDGET * n_ctx))].sum()
        ref = stats.query("layer == @layer and kv_head == @h")[f"mu_{BUDGET}"].item()
        assert abs(mu - ref) < 1e-4, f"tail mass {mu:.5f} != stored {ref:.5f} (layer {layer}, head {h})"
        out[key] = a
    return out, n_ctx


def plot(attn: dict[str, np.ndarray], n_ctx: int, out: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.edgecolor": INK2,
            "axes.labelcolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "legend.frameon": False,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.subplots_adjust(wspace=0.22)
    nb = n_ctx // BIN
    for ax, (key, _, _, title, verdict) in zip(axes, HEADS):
        a = attn[key]
        kept = np.zeros(n_ctx, bool)
        kept[np.argsort(a)[::-1][: int(np.ceil(BUDGET * n_ctx))]] = True
        k = np.where(kept, a, 0)[: nb * BIN].reshape(nb, BIN).sum(1)
        t = np.where(~kept, a, 0)[: nb * BIN].reshape(nb, BIN).sum(1)
        x = np.arange(nb) * BIN
        kw = {"width": BIN, "align": "edge", "edgecolor": "white", "linewidth": 1}
        ax.bar(x, k, color=BLUE, label="Kept: top 25% of tokens", **kw)
        ax.bar(x, t, bottom=k, color=ORANGE, label="Discarded (tail mass)", **kw)
        ax.set_title(
            f"{title}\n{a[~kept].sum():.1%} of attention discarded\n→ {verdict}",
            loc="left",
            fontsize=12,
            color=INK,
        )
        ax.set_ylim(0, (k + t).max() * 1.08)
        ax.set_xlim(0, nb * BIN)
        ax.set_xlabel("Context position (bins of 64 tokens)")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    axes[0].set_ylabel("Share of attention")
    axes[0].legend(loc="upper left", fontsize=11)
    fig.suptitle(
        "Same model, same document, same 25% budget: where attention goes decides the compressor",
        x=0.06,
        ha="left",
        fontsize=14,
        fontweight="bold",
        y=1.06,
    )
    fig.text(
        0.06,
        -0.04,
        f"OLMo-2-1B, one held-out FineWeb-Edu document ({n_ctx:,} context tokens); mean attention of the last 128 "
        "queries. KL ratios: TurboQuant (2-bit values) vs H2O, averaged over 12 documents.",
        fontsize=9,
        color=INK2,
    )
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"attention_peaked_vs_flat.{ext}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", default="configs/e3_family2.yaml")
    p.add_argument("--e3-dir", type=Path, default=Path("outputs/aws/e3/outputs/e3"))
    p.add_argument("--seq", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("reports/figures/final"))
    args = p.parse_args()
    attn, n_ctx = mean_attention(args.config, args.e3_dir, args.seq)
    plot(attn, n_ctx, args.out)


if __name__ == "__main__":
    main()
