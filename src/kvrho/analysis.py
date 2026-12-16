"""Loading and aggregating E1/E3 outputs for figures (notebooks only plot; logic lives here)."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

PYTHIA_TOKENS_PER_STEP = 1024 * 2048  # batch size x context length


def model_size(model_id: str) -> float | None:
    """Parameter count parsed from a model id like 'EleutherAI/pythia-160m' -> 1.6e8."""
    m = re.search(r"(\d+(?:\.\d+)?)([mb])\b", model_id.lower())
    return float(m.group(1)) * (1e6 if m.group(2) == "m" else 1e9) if m else None


def load_e1(out_dir: str | Path) -> pd.DataFrame:
    """All E1 parquet files under out_dir, with model size and tokens seen (Pythia) added."""
    files = sorted(Path(out_dir).glob("*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no E1 outputs under {out_dir}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df["model_short"] = df["model"].str.split("/").str[-1]
    df["params"] = df["model"].map(model_size)
    is_pythia = df["model"].str.contains("pythia", case=False)
    df.loc[is_pythia, "tokens_seen"] = df.loc[is_pythia, "step"] * PYTHIA_TOKENS_PER_STEP
    return df


def e1_by_checkpoint(df: pd.DataFrame, cols=("rho_raw", "rho_centered", "logit_spread_med")) -> pd.DataFrame:
    """Median and interquartile range over (sequence, layer, head) for each (model, step)."""
    g = df.groupby(["model_short", "params", "step"])[list(cols)]
    out = (
        g.median()
        .add_suffix("_med")
        .join(g.quantile(0.25).add_suffix("_q25"))
        .join(g.quantile(0.75).add_suffix("_q75"))
    )
    return out.reset_index().sort_values(["params", "step"])


def load_e3(out_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(dkl, stats) concatenated over all models and sequences under out_dir. If deployable context statistics
    (seq<i>_ctxstats.parquet, from scripts/e3_context_stats.py) exist, their columns are merged into stats."""
    root = Path(out_dir)
    dkl = pd.concat([pd.read_parquet(f) for f in sorted(root.glob("*/seq*_dkl.parquet"))], ignore_index=True)
    stats = pd.concat(
        [pd.read_parquet(f) for f in sorted(root.glob("*/seq*_stats.parquet"))], ignore_index=True
    )
    for pattern in (
        "*/seq*_ctxstats.parquet",
        "*/seq*_ctxq.parquet",
        "*/seq*_ctxabl.parquet",
    ):  # mean, quantile, ablation
        ctx_files = sorted(root.glob(pattern))
        if ctx_files:
            ctx = pd.concat([pd.read_parquet(f) for f in ctx_files], ignore_index=True).drop(
                columns=["doc_id"]
            )
            stats = stats.merge(ctx, on=["model", "seq_idx", "layer", "kv_head"], how="left")
    return dkl, stats


def e3_per_head(dkl: pd.DataFrame, stats: pd.DataFrame, budget: float) -> pd.DataFrame:
    """One row per (model, layer, kv_head, method) at a budget: mean delta-KL over sequences and seeds,
    joined with the head's statistics averaged over sequences."""
    d = dkl[(dkl.budget_frac == budget) & dkl.dkl.notna()]
    d = d.groupby(["model", "layer", "kv_head", "method"], as_index=False)[["dkl", "op_err_rel"]].mean()
    num = stats.select_dtypes("number").columns.difference(
        ["layer", "kv_head", "seq_idx", "seq_len", "n_cont"]
    )
    s = stats.groupby(["model", "layer", "kv_head"], as_index=False)[list(num)].mean()
    return d.merge(s, on=["model", "layer", "kv_head"])


def noise_floor(dkl: pd.DataFrame) -> float:
    """Largest |delta-KL| of the Exact method: differences below a few times this are round-off."""
    return float(dkl.loc[dkl.method == "exact", "dkl"].abs().max())


def spearman(a, b) -> float:
    """Spearman rank correlation (no scipy dependency)."""
    return float(pd.Series(list(a)).rank().corr(pd.Series(list(b)).rank()))


def spearman_ci(a, b, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """(rho, lo, hi): Spearman correlation with a bootstrap 95% interval over items (heads)."""
    a, b = np.asarray(list(a), dtype=float), np.asarray(list(b), dtype=float)
    rng = np.random.default_rng(seed)
    boots = [spearman(a[i], b[i]) for i in (rng.integers(0, len(a), len(a)) for _ in range(n_boot))]
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return spearman(a, b), float(lo), float(hi)


PER_TOKEN = ("qjl_v4_c", "tq_v2_c", "tq_v4_c")
DEPLOYABLE_SUBSETS = ("h2o", "uniform", "coreset_kh")


def winner_table(dkl: pd.DataFrame, stats: pd.DataFrame, budget: float) -> pd.DataFrame:
    """Per (model, head): best per-token and best deployable-subset delta-KL, their log10 ratio (< 0: per-token
    wins), the winning deployable method, and the head's statistics."""
    ph = e3_per_head(dkl, stats, budget)
    w = ph[ph.method != "exact"].pivot_table(
        index=["model", "layer", "kv_head"], columns="method", values="dkl"
    )
    pt = [c for c in PER_TOKEN if c in w]
    sub = [c for c in DEPLOYABLE_SUBSETS if c in w]
    out = pd.DataFrame(
        {
            "best_per_token": w[pt].min(axis=1),
            "best_subset": w[sub].min(axis=1),
            "winner": w[pt + sub].idxmin(axis=1),
        }
    )
    out["log_ratio"] = np.log10(out.best_per_token / out.best_subset)
    s = ph.drop_duplicates(["model", "layer", "kv_head"]).set_index(["model", "layer", "kv_head"])
    return out.join(s.drop(columns=["method", "dkl", "op_err_rel"])).reset_index()


def head_choice_table(
    dkl: pd.DataFrame, stats: pd.DataFrame, budget: float, per_token: str = "tq_v2_c", subset: str = "h2o"
) -> pd.DataFrame:
    """Per (model, head): delta-KL of the two candidate methods (mean over sequences/seeds) and head statistics."""
    ph = e3_per_head(dkl, stats, budget)
    w = ph.pivot_table(index=["model", "layer", "kv_head"], columns="method", values="dkl")[
        [per_token, subset]
    ]
    w.columns = ["dkl_per_token", "dkl_subset"]
    s = ph.drop_duplicates(["model", "layer", "kv_head"]).set_index(["model", "layer", "kv_head"])
    return w.join(s.drop(columns=["method", "dkl", "op_err_rel"])).dropna(
        subset=["dkl_per_token", "dkl_subset"]
    )


def _rule_loss(t: pd.DataFrame, stat: str, tau: float, sign: int) -> float:
    """Total delta-KL when each head uses per-token iff sign * (stat - tau) > 0."""
    use_pt = sign * (t[stat] - tau) > 0
    return float(np.where(use_pt, t.dkl_per_token, t.dkl_subset).sum())


def _fit_threshold(
    groups: list[tuple[np.ndarray, np.ndarray, np.ndarray]], objective: str = "sum"
) -> tuple[float, int]:
    """(threshold, sign) minimizing the mean over models of (rule loss / oracle loss) (objective="sum"), or the mean
    over all training heads of log(chosen delta-KL / oracle delta-KL) (objective="log", every head weighs the same).

    groups: one (stat, dkl_per_token, dkl_subset) triple of arrays per training model. The rule uses per-token iff
    sign * (stat - threshold) > 0 (NaN statistics never choose per-token). Candidates are every distinct split of
    the training values (midpoints, plus "all one way" at both ends); ties go to sign +1, then the lower threshold.
    """
    allx = np.concatenate([x for x, _, _ in groups])
    vals = np.unique(allx[~np.isnan(allx)])
    grid = np.concatenate([[vals[0] - 1], (vals[:-1] + vals[1:]) / 2, [vals[-1] + 1]])
    total = np.zeros((2, len(grid)))
    n_heads = sum(len(x) for x, _, _ in groups)
    for x, p, sub in groups:
        if objective == "log":  # per-head log ratio to the oracle; summed, then averaged over all heads
            o = np.minimum(p, sub)
            p, sub, scale = np.log(p / o), np.log(sub / o), float(n_heads)
        elif objective == "sum":
            scale = float(np.minimum(p, sub).sum())
        else:
            raise ValueError(f"unknown objective {objective!r}")
        ok = ~np.isnan(x)
        nan_loss = sub[~ok].sum()  # heads without the statistic always use the subset method
        order = np.argsort(x[ok], kind="stable")
        xs, ps, ss = x[ok][order], p[ok][order], sub[ok][order]
        pc, sc = np.concatenate([[0.0], np.cumsum(ps)]), np.concatenate([[0.0], np.cumsum(ss)])
        k_le = np.searchsorted(xs, grid, side="right")  # sign +1: subset for x <= tau
        k_lt = np.searchsorted(xs, grid, side="left")  # sign -1: per-token for x < tau
        total[0] += (sc[k_le] + (pc[-1] - pc[k_le]) + nan_loss) / scale
        total[1] += (pc[k_lt] + (sc[-1] - sc[k_lt]) + nan_loss) / scale
    best = int(np.argmin(total.ravel()))  # first minimum: sign +1 before -1, lower threshold first
    return float(grid[best % len(grid)]), (1 if best < len(grid) else -1)


def evaluate_threshold_rules(
    table: pd.DataFrame, stats_cols, test_table: pd.DataFrame | None = None, objective: str = "sum"
) -> pd.DataFrame:
    """Leave-one-model-out evaluation of single-statistic threshold rules (T2 decision rule, H3).

    For each held-out model and statistic, fit (threshold, direction) on the other models by minimizing the mean
    over training models of (rule loss / oracle loss); then report on the held-out model the fraction of the gap
    between the best uniform assignment (all per-token or all subset, whichever is better there) and the per-head
    oracle that the rule recovers: 1 = oracle, 0 = no better than the best uniform choice, < 0 = worse.
    Loss = summed per-head delta-KL (a first-order proxy for compressing every head at once).

    test_table: if given (same layout, e.g. built from other documents), the held-out model is scored on it
    instead of on `table`, so the threshold is fitted on different documents *and* different models. Only models
    present in test_table are held out. objective: how the threshold is fitted ("sum": summed loss / oracle per
    model, the original rule; "log": mean per-head log ratio to the oracle, every head weighs the same).
    """
    rows = []
    models = sorted(table.index.get_level_values("model").unique())
    test_src = table if test_table is None else test_table
    test_models = set(test_src.index.get_level_values("model"))
    for test in models:
        if test not in test_models:
            continue
        train = table[table.index.get_level_values("model") != test]
        te = test_src.xs(test, level="model")
        oracle_te = float(np.minimum(te.dkl_per_token, te.dkl_subset).sum())
        uniform_te = min(float(te.dkl_per_token.sum()), float(te.dkl_subset.sum()))
        for stat in stats_cols:
            groups = [
                (g[stat].to_numpy(float), g.dkl_per_token.to_numpy(float), g.dkl_subset.to_numpy(float))
                for _, g in train.groupby(level="model")
            ]
            tau, sign = _fit_threshold(groups, objective)
            loss_te = _rule_loss(te, stat, tau, sign)
            gap = uniform_te - oracle_te
            rows.append(
                {
                    "test_model": test,
                    "statistic": stat,
                    "threshold": tau,
                    "direction": "per-token if above" if sign > 0 else "per-token if below",
                    "gap_recovered": (uniform_te - loss_te) / gap if gap > 0 else float("nan"),
                    "loss_over_oracle": loss_te / oracle_te,
                    "uniform_over_oracle": uniform_te / oracle_te,
                }
            )
    return pd.DataFrame(rows)


def document_folds(seq_idx, k: int = 2) -> list[tuple[set, set]]:
    """k (fit, test) splits of the sequence indices: sequence i goes to the test side of fold i % k."""
    seqs = sorted({int(x) for x in seq_idx})
    return [({s for i, s in enumerate(seqs) if i % k != f}, set(seqs[f::k])) for f in range(k)]


def heldout_rule_eval(
    dkl: pd.DataFrame,
    stats: pd.DataFrame,
    stats_cols,
    budget: float = 0.25,
    k: int = 2,
    per_token: str = "tq_v2_c",
    subset: str = "h2o",
    test_models=None,
) -> pd.DataFrame:
    """Threshold rules fitted on some documents of the other models, scored on *other* documents of the held-out
    model (k document folds; one row per fold, test model, statistic). test_models: models to hold out (default
    all); the others are only used for fitting, e.g. fit on the public models and test on our own."""
    rows = []
    for f, (fit, test) in enumerate(document_folds(dkl.seq_idx, k)):
        tf = head_choice_table(
            dkl[dkl.seq_idx.isin(fit)], stats[stats.seq_idx.isin(fit)], budget, per_token, subset
        )
        tt = head_choice_table(
            dkl[dkl.seq_idx.isin(test)], stats[stats.seq_idx.isin(test)], budget, per_token, subset
        )
        if not test_models:  # leave-one-model-out over every model
            rows.append(evaluate_threshold_rules(tf, stats_cols, test_table=tt).assign(fold=f))
            continue
        fit_others = tf[~tf.index.get_level_values("model").isin(test_models)]
        for m in test_models:
            fit_table = pd.concat([fit_others, tf.xs(m, level="model", drop_level=False)])
            r = evaluate_threshold_rules(
                fit_table, stats_cols, test_table=tt.xs(m, level="model", drop_level=False)
            )
            rows.append(r.assign(fold=f))
    return pd.concat(rows, ignore_index=True)


def bootstrap_e3(
    dkl: pd.DataFrame,
    stats: pd.DataFrame,
    stat: str,
    budget: float = 0.25,
    n_boot: int = 200,
    seed: int = 0,
    per_token: str = "tq_v2_c",
    subset: str = "h2o",
    test_models=None,
) -> pd.DataFrame:
    """Bootstrap 95% intervals for, per model: the fraction of heads where per-token wins (best per-token method
    vs best deployable subset method), and the gap recovered by the `stat` threshold rule (leave-one-model-out, or
    fitted on the non-test models only if test_models is given).

    Each replicate resamples, independently for every model, the documents (sequences) with replacement and the
    seeds of the randomized methods with replacement, then recomputes the per-head means (weighted by how often
    each document / seed was drawn), refits the threshold, and rescores. Returns one row per model with the point
    estimate and the 2.5 / 97.5 percentiles.
    """
    rng = np.random.default_rng(seed)
    methods = list(dict.fromkeys([*PER_TOKEN, *DEPLOYABLE_SUBSETS, per_token, subset]))
    d = dkl[(dkl.budget_frac == budget) & dkl.dkl.notna() & dkl.method.isin(methods)].copy()
    d["seed_i"] = d["seed"].fillna(-1).astype(int)
    keys = ["model", "layer", "kv_head"]
    st = stats[[*keys, "seq_idx", stat]].copy()
    models = sorted(d.model.unique())
    m_idx = {m: i for i, m in enumerate(models)}
    seqs = {m: np.sort(d.loc[d.model == m, "seq_idx"].unique()) for m in models}
    seeds = np.sort(d.loc[d.seed_i >= 0, "seed_i"].unique())

    hd = d.groupby([*keys, "method"]).ngroup().to_numpy()
    hd_index = d.groupby([*keys, "method"]).size().index
    hs = st.groupby(keys).ngroup().to_numpy()
    hs_index = st.groupby(keys).size().index
    d_model, d_seq, d_seed, d_val = (
        d.model.map(m_idx).to_numpy(),
        d.seq_idx.to_numpy(),
        d.seed_i.to_numpy(),
        d.dkl.to_numpy(),
    )
    s_model, s_seq, s_val = st.model.map(m_idx).to_numpy(), st.seq_idx.to_numpy(), st[stat].to_numpy(float)
    max_seq = int(max(x.max() for x in seqs.values())) + 1

    def summarize(seq_w: np.ndarray, seed_w: np.ndarray) -> dict:
        w = seq_w[d_model, d_seq] * np.where(d_seed >= 0, seed_w[d_model, np.maximum(d_seed, 0)], 1.0)
        mean = np.bincount(hd, w * d_val, len(hd_index)) / np.maximum(
            np.bincount(hd, w, len(hd_index)), 1e-300
        )
        wide = pd.Series(mean, index=hd_index).unstack("method")
        ws = seq_w[s_model, s_seq]
        sv = np.bincount(hs, ws * np.nan_to_num(s_val), len(hs_index)) / np.maximum(
            np.bincount(hs, ws, len(hs_index)), 1e-300
        )
        table = pd.DataFrame({"dkl_per_token": wide[per_token], "dkl_subset": wide[subset]}).join(
            pd.Series(sv, index=hs_index, name=stat)
        )
        pt = [c for c in PER_TOKEN if c in wide]
        sub = [c for c in DEPLOYABLE_SUBSETS if c in wide]
        win = (wide[pt].min(axis=1) < wide[sub].min(axis=1)).groupby(level="model").mean()
        if test_models:
            fit = table[~table.index.get_level_values("model").isin(test_models)]
            rules = pd.concat(
                [
                    evaluate_threshold_rules(
                        pd.concat([fit, table.xs(m, level="model", drop_level=False)]), [stat]
                    ).query("test_model == @m")
                    for m in test_models
                ]
            )
        else:
            rules = evaluate_threshold_rules(table, [stat])
        gap = rules.set_index("test_model").gap_recovered
        return {m: (win.get(m, np.nan), gap.get(m, np.nan)) for m in models}

    ones_seq = np.zeros((len(models), max_seq))
    for m in models:
        ones_seq[m_idx[m], seqs[m]] = 1.0
    ones_seed = np.ones((len(models), max(1, len(seeds))))
    point = summarize(ones_seq, ones_seed)
    boots = []
    for _ in range(n_boot):
        seq_w = np.zeros((len(models), max_seq))
        seed_w = np.zeros((len(models), max(1, len(seeds))))
        for m in models:
            i = m_idx[m]
            np.add.at(seq_w[i], rng.choice(seqs[m], len(seqs[m])), 1.0)
            if len(seeds):
                np.add.at(seed_w[i], rng.choice(len(seeds), len(seeds)), 1.0)
        boots.append(summarize(seq_w, seed_w))
    rows = []
    for m in models:
        win_b = np.array([b[m][0] for b in boots])
        gap_b = np.array([b[m][1] for b in boots])
        rows.append(
            {
                "model": m,
                "per_token_win_frac": point[m][0],
                "win_lo": np.nanpercentile(win_b, 2.5),
                "win_hi": np.nanpercentile(win_b, 97.5),
                f"gap_recovered_{stat}": point[m][1],
                "gap_lo": np.nanpercentile(gap_b, 2.5) if np.isfinite(gap_b).any() else np.nan,
                "gap_hi": np.nanpercentile(gap_b, 97.5) if np.isfinite(gap_b).any() else np.nan,
                "n_seqs": len(seqs[m]),
            }
        )
    return pd.DataFrame(rows)


def rule_variant_eval(
    dkl: pd.DataFrame,
    stats: pd.DataFrame,
    variants: dict[str, dict],
    budget: float = 0.25,
    k: int = 2,
    per_token: str = "tq_v2_c",
    subset: str = "h2o",
    test_models=None,
) -> pd.DataFrame:
    """Held-out evaluation of threshold-rule variants: fitted on other models *and* other documents (k folds),
    scored on the held-out model's other documents. test_models: hold out only these and fit on the remaining
    (non-test) models; default: leave-one-model-out over all.

    variants: {name: {"stat": column, "objective": "sum" | "log", "factor": f}}: fit (threshold, sign) on the
    statistic with the objective, then use per-token iff sign * (stat - factor * threshold) > 0 (factor < 1 with
    sign +1 sends more borderline heads to per-token). One row per (variant, test model, fold): rule / oracle and
    best-single / oracle (summed delta-KL), and the fraction of heads where the rule picks the better method.
    """
    rows = []
    for f, (fit, test) in enumerate(document_folds(dkl.seq_idx, k)):
        tf = head_choice_table(
            dkl[dkl.seq_idx.isin(fit)], stats[stats.seq_idx.isin(fit)], budget, per_token, subset
        )
        tt = head_choice_table(
            dkl[dkl.seq_idx.isin(test)], stats[stats.seq_idx.isin(test)], budget, per_token, subset
        )
        all_models = sorted(tt.index.get_level_values("model").unique())
        for m in test_models or all_models:
            train_models = [x for x in all_models if x != m and (not test_models or x not in test_models)]
            te = tt.xs(m, level="model")
            oracle = float(np.minimum(te.dkl_per_token, te.dkl_subset).sum())
            uniform = min(float(te.dkl_per_token.sum()), float(te.dkl_subset.sum()))
            better_pt = te.dkl_per_token < te.dkl_subset
            for name, v in variants.items():
                groups = [
                    (
                        g[v["stat"]].to_numpy(float),
                        g.dkl_per_token.to_numpy(float),
                        g.dkl_subset.to_numpy(float),
                    )
                    for mm, g in tf.groupby(level="model")
                    if mm in train_models
                ]
                tau, sign = _fit_threshold(groups, v.get("objective", "sum"))
                tau_used = v.get("factor", 1.0) * tau
                use_pt = sign * (te[v["stat"]] - tau_used) > 0
                loss = float(np.where(use_pt, te.dkl_per_token, te.dkl_subset).sum())
                rows.append(
                    {
                        "variant": name,
                        "test_model": m,
                        "fold": f,
                        "threshold": tau_used,
                        "sign": sign,
                        "rule_over_oracle": loss / oracle,
                        "uniform_over_oracle": uniform / oracle,
                        "right_choice": float((use_pt == better_pt).mean()),
                    }
                )
    return pd.DataFrame(rows)


def calibrated_choice_eval(
    dkl: pd.DataFrame,
    stats: pd.DataFrame,
    budget: float = 0.25,
    k: int = 2,
    n_calib: int | None = None,
    per_token: str = "tq_v2_c",
    subset: str = "h2o",
    models=None,
) -> pd.DataFrame:
    """Per-model calibration: for each head, use whichever method had lower mean delta-KL on the calibration
    documents (the fit side of each document fold, optionally only its first n_calib sequences), then score on the
    held-out documents of the same model. One row per (model, fold): calibrated / oracle and best-single / oracle
    (summed delta-KL), and the fraction of heads where the calibrated choice is right on the held-out documents."""
    rows = []
    for f, (fit, test) in enumerate(document_folds(dkl.seq_idx, k)):
        fit = set(sorted(fit)[:n_calib]) if n_calib else fit
        tf = head_choice_table(
            dkl[dkl.seq_idx.isin(fit)], stats[stats.seq_idx.isin(fit)], budget, per_token, subset
        )
        tt = head_choice_table(
            dkl[dkl.seq_idx.isin(test)], stats[stats.seq_idx.isin(test)], budget, per_token, subset
        )
        for m in models or sorted(tt.index.get_level_values("model").unique()):
            a = tf.xs(m, level="model")
            t = tt.xs(m, level="model").reindex(a.index)
            use_pt = a.dkl_per_token < a.dkl_subset
            oracle = float(np.minimum(t.dkl_per_token, t.dkl_subset).sum())
            rows.append(
                {
                    "model": m,
                    "fold": f,
                    "n_calib": len(fit),
                    "calibrated_over_oracle": float(np.where(use_pt, t.dkl_per_token, t.dkl_subset).sum())
                    / oracle,
                    "uniform_over_oracle": min(float(t.dkl_per_token.sum()), float(t.dkl_subset.sum()))
                    / oracle,
                    "right_choice": float((use_pt == (t.dkl_per_token < t.dkl_subset)).mean()),
                }
            )
    return pd.DataFrame(rows)


def subset_failure_profile(
    dkl: pd.DataFrame, budget: float = 0.25, method: str = "h2o", n_top: int = 3
) -> pd.DataFrame:
    """Per model: how concentrated and how persistent a subset method's errors are across heads.

    top_share: fraction of the method's total delta-KL (all heads, all sequences) from its n_top worst heads;
    persistence: Spearman correlation of per-head mean delta-KL between even- and odd-indexed sequences;
    top5_overlap: fraction of each sequence's 5 worst heads that are among the model's 5 worst overall."""
    d = dkl[(dkl.budget_frac == budget) & (dkl.method == method) & dkl.dkl.notna()]
    rows = []
    for m, g in d.groupby("model"):
        per_head = g.groupby(["layer", "kv_head"]).dkl.sum().sort_values(ascending=False)
        ev = g[g.seq_idx % 2 == 0].groupby(["layer", "kv_head"]).dkl.mean()
        od = g[g.seq_idx % 2 == 1].groupby(["layer", "kv_head"]).dkl.mean().reindex(ev.index)
        cell = g.groupby(["seq_idx", "layer", "kv_head"]).dkl.mean().reset_index()
        top5 = cell.sort_values("dkl", ascending=False).groupby("seq_idx").head(5)
        worst5 = set(per_head.index[:5])
        rows.append(
            {
                "model": m,
                "n_heads": len(per_head),
                "top_share": float(per_head.iloc[:n_top].sum() / per_head.sum()),
                "persistence": spearman(ev, od),
                "top5_overlap": float(np.mean([(r.layer, r.kv_head) in worst5 for r in top5.itertuples()])),
                "worst_heads": [(int(layer), int(h)) for layer, h in per_head.index[:5]],
            }
        )
    return pd.DataFrame(rows)


def load_multihead(root: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(results, assignments) from scripts/e3_additivity.py outputs under root."""
    root = Path(root)
    res = pd.concat(
        [pd.read_parquet(f) for f in sorted(root.glob("*/seq*_multihead.parquet"))], ignore_index=True
    )
    asg = pd.concat(
        [pd.read_parquet(f) for f in sorted(root.glob("*/assignments.parquet"))], ignore_index=True
    )
    return res, asg


def additivity_table(
    res: pd.DataFrame, asg: pd.DataFrame, dkl: pd.DataFrame, budget: float = 0.25
) -> pd.DataFrame:
    """Per (model, assignment, sequence): model-level delta-KL (all heads compressed at once) next to the sum of the
    single-head delta-KLs of the same methods (seed 0 for randomized methods), and their ratio."""
    d = dkl[(dkl.budget_frac == budget) & (dkl.seed.isna() | (dkl.seed == 0))]
    single = d.set_index(["model", "seq_idx", "layer", "kv_head", "method"]).dkl
    rows = []
    for (m, a), g in asg.groupby(["model", "assignment"]):
        for s in sorted(res.loc[res.model == m, "seq_idx"].unique()):
            keys = [(m, s, r.layer, r.kv_head, r.method) for r in g.itertuples()]
            hit = res[(res.model == m) & (res.seq_idx == s) & (res.assignment == a)]
            rows.append(
                {
                    "model": m,
                    "assignment": a,
                    "seq_idx": s,
                    "summed_single": single.reindex(keys).sum(),
                    "model_level": hit.dkl.item(),
                }
            )
    out = pd.DataFrame(rows)
    out["ratio"] = out.model_level / out.summed_single
    return out
