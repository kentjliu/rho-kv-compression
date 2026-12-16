import pandas as pd
import pytest

from kvrho.analysis import e1_by_checkpoint, e3_per_head, model_size, noise_floor


def test_model_size_parsing():
    assert model_size("EleutherAI/pythia-160m") == 160e6
    assert model_size("EleutherAI/pythia-1.4b") == 1.4e9
    assert model_size("Qwen/Qwen2.5-7B") == 7e9


def test_aggregations():
    e1 = pd.DataFrame(
        {
            "model_short": "m",
            "params": 1.0,
            "step": [0, 0, 10, 10],
            "rho_raw": [1, 3, 5, 7],
            "rho_centered": [1, 1, 2, 2],
            "logit_spread_med": [1, 1, 1, 1],
        }
    )
    ck = e1_by_checkpoint(e1)
    assert ck.rho_raw_med.tolist() == [2.0, 6.0]

    dkl = pd.DataFrame(
        {
            "model": "m",
            "layer": 0,
            "kv_head": 0,
            "method": ["exact", "a", "a"],
            "budget_frac": 0.25,
            "dkl": [1e-7, 1e-3, 3e-3],
            "op_err_rel": [0.0, 0.1, 0.3],
            "seq_idx": [0, 0, 1],
        }
    )
    stats = pd.DataFrame(
        {"model": "m", "layer": [0, 0], "kv_head": [0, 0], "seq_idx": [0, 1], "rho_centered": [10.0, 20.0]}
    )
    ph = e3_per_head(dkl, stats, 0.25)
    assert ph[ph.method == "a"].dkl.item() == 2e-3 and ph.rho_centered.iloc[0] == 15.0
    assert noise_floor(dkl) == 1e-7


def test_spearman_and_ci():
    from kvrho.analysis import spearman, spearman_ci

    x = list(range(50))
    assert spearman(x, [v**3 for v in x]) == 1.0 and spearman(x, x[::-1]) == -1.0
    rho, lo, hi = spearman_ci(x, [v + (7 if v % 5 == 0 else 0) for v in x])
    assert lo <= rho <= hi and rho > 0.9


def test_winner_table():
    from kvrho.analysis import winner_table

    rows = []
    for head, (pt, sub) in enumerate([(1e-4, 1e-3), (1e-3, 1e-5)]):
        for m, v in [
            ("exact", 1e-10),
            ("tq_v2_c", pt),
            ("h2o", sub),
            ("uniform", 1e-2),
            ("coreset_kh", 1e-2),
        ]:
            rows.append(
                {
                    "model": "m",
                    "layer": 0,
                    "kv_head": head,
                    "method": m,
                    "budget_frac": 0.25,
                    "dkl": v,
                    "op_err_rel": 0.1,
                    "seq_idx": 0,
                }
            )
    stats = pd.DataFrame({"model": "m", "layer": 0, "kv_head": [0, 1], "seq_idx": 0, "mu_0.25": [0.3, 0.01]})
    t = winner_table(pd.DataFrame(rows), stats, 0.25).set_index("kv_head")
    assert t.loc[0, "winner"] == "tq_v2_c" and t.loc[0, "log_ratio"] < 0
    assert t.loc[1, "winner"] == "h2o" and t.loc[1, "log_ratio"] > 0 and t.loc[1, "mu_0.25"] == 0.01


def test_threshold_rule_recovers_oracle_when_statistic_separates():
    import numpy as np

    from kvrho.analysis import evaluate_threshold_rules

    rng = np.random.default_rng(0)
    rows = []
    for m in ["a", "b", "c"]:
        for h in range(40):
            mu = rng.choice(
                [rng.uniform(0.01, 0.15), rng.uniform(0.25, 0.4)]
            )  # margin around the 0.2 boundary
            # per-token is better exactly when mu > 0.2; an uninformative statistic is included for contrast
            rows.append(
                {
                    "model": m,
                    "layer": 0,
                    "kv_head": h,
                    "mu": mu,
                    "noise": rng.uniform(),
                    "dkl_per_token": 1e-4 if mu > 0.2 else 1e-2,
                    "dkl_subset": 1e-3,
                }
            )
    table = pd.DataFrame(rows).set_index(["model", "layer", "kv_head"])
    res = evaluate_threshold_rules(table, ["mu", "noise"]).set_index(["test_model", "statistic"])
    for m in ["a", "b", "c"]:
        assert res.loc[(m, "mu"), "gap_recovered"] > 0.95
        assert res.loc[(m, "mu"), "direction"] == "per-token if above"
        assert res.loc[(m, "noise"), "gap_recovered"] < 0.6


def test_load_e3_merges_context_stats(tmp_path):
    from kvrho.analysis import load_e3

    d = tmp_path / "m"
    d.mkdir()
    base = {"model": "m", "seq_idx": 0, "layer": [0, 0], "kv_head": [0, 1], "doc_id": "x"}
    pd.DataFrame({**base, "method": "exact", "budget_frac": 0.25, "dkl": 1e-9}).to_parquet(
        d / "seq0_dkl.parquet"
    )
    pd.DataFrame({**base, "rho_centered": [1.0, 2.0]}).to_parquet(d / "seq0_stats.parquet")
    _, stats = load_e3(tmp_path)
    assert "mu_ctx_0.25" not in stats
    pd.DataFrame({**base, "mu_ctx_0.25": [0.1, 0.2]}).to_parquet(d / "seq0_ctxstats.parquet")
    _, stats = load_e3(tmp_path)
    assert stats.set_index("kv_head")["mu_ctx_0.25"].to_dict() == {0: 0.1, 1: 0.2} and len(stats) == 2


def test_additivity_table():
    from kvrho.analysis import additivity_table

    dkl = pd.DataFrame(
        {
            "model": "m",
            "seq_idx": 0,
            "layer": 0,
            "kv_head": [0, 1, 0, 1],
            "budget_frac": 0.25,
            "method": ["h2o", "h2o", "tq_v2_c", "tq_v2_c"],
            "seed": pd.array([None, None, 0, 0], "Int64"),
            "dkl": [1e-3, 2e-3, 5e-4, 4e-3],
        }
    )
    asg = pd.DataFrame(
        {
            "model": "m",
            "assignment": ["mix", "mix"],
            "layer": 0,
            "kv_head": [0, 1],
            "method": ["tq_v2_c", "h2o"],
        }
    )
    res = pd.DataFrame({"model": ["m"], "seq_idx": [0], "assignment": ["mix"], "dkl": [5e-3]})
    t = additivity_table(res, asg, dkl)
    assert abs(t.summed_single.item() - 2.5e-3) < 1e-12 and abs(t.ratio.item() - 2.0) < 1e-9


def test_fast_threshold_fit_matches_brute_force():
    import numpy as np

    from kvrho.analysis import _fit_threshold

    def brute(groups):
        allx = np.concatenate([x for x, _, _ in groups])
        vals = np.unique(allx[~np.isnan(allx)])
        grid = np.concatenate([[vals[0] - 1], (vals[:-1] + vals[1:]) / 2, [vals[-1] + 1]])
        best = None
        for sign in (1, -1):
            for tau in grid:
                loss = np.mean(
                    [
                        np.where(sign * (x - tau) > 0, p, s).sum() / np.minimum(p, s).sum()
                        for x, p, s in groups
                    ]
                )
                if best is None or loss < best[0] - 1e-12:
                    best = (loss, tau, sign)
        return best[1], best[2]

    rng = np.random.default_rng(1)
    for trial in range(30):
        groups = []
        for _ in range(3):
            n = int(rng.integers(5, 40))
            x = np.round(rng.uniform(0, 1, n), 1)  # ties
            x[rng.uniform(size=n) < 0.1] = np.nan  # missing statistics never choose per-token
            groups.append((x, rng.lognormal(0, 1, n), rng.lognormal(0, 1, n)))
        assert _fit_threshold(groups) == pytest.approx(brute(groups)), trial


def synthetic_e3(n_models=3, n_seqs=4, n_heads=30, seed=0):
    """dkl/stats tables where per-token (tq_v2_c) beats h2o exactly when the head's mu > 0.2."""
    import numpy as np

    rng = np.random.default_rng(seed)
    dkl, stats = [], []
    for m in range(n_models):
        mu = rng.choice([0.1, 0.3], n_heads)
        for s in range(n_seqs):
            for h in range(n_heads):
                noise = rng.lognormal(0, 0.1)
                stats.append(
                    {
                        "model": f"m{m}",
                        "seq_idx": s,
                        "layer": 0,
                        "kv_head": h,
                        "mu": mu[h] + rng.normal(0, 0.01),
                    }
                )
                base = {
                    "model": f"m{m}",
                    "seq_idx": s,
                    "layer": 0,
                    "kv_head": h,
                    "budget_frac": 0.25,
                    "op_err_rel": 0.0,
                }
                dkl.append({**base, "method": "h2o", "seed": pd.NA, "dkl": 1e-3 * noise})
                for sd in (0, 1):
                    v = (1e-4 if mu[h] > 0.2 else 1e-2) * noise * rng.lognormal(0, 0.1)
                    dkl.append({**base, "method": "tq_v2_c", "seed": sd, "dkl": v})
    d = pd.DataFrame(dkl)
    d["seed"] = d["seed"].astype("Int64")
    return d, pd.DataFrame(stats)


def test_document_folds_partition_sequences():
    from kvrho.analysis import document_folds

    folds = document_folds([0, 1, 2, 3, 4, 5, 3, 1], k=2)
    assert folds == [({1, 3, 5}, {0, 2, 4}), ({0, 2, 4}, {1, 3, 5})]
    for fit, test in document_folds(range(12), k=3):
        assert not fit & test and fit | test == set(range(12))


def test_heldout_rule_eval_fits_and_tests_on_different_documents():
    from kvrho.analysis import heldout_rule_eval

    d, s = synthetic_e3()
    r = heldout_rule_eval(d, s, ["mu"], budget=0.25, k=2)
    assert len(r) == 2 * 3 and set(r.fold) == {0, 1}
    assert (r.gap_recovered > 0.95).all() and (r.direction == "per-token if above").all()
    only = heldout_rule_eval(d, s, ["mu"], budget=0.25, k=2, test_models=["m2"])
    assert set(only.test_model) == {"m2"} and len(only) == 2


def test_bootstrap_e3_intervals_cover_truth():
    from kvrho.analysis import bootstrap_e3

    d, s = synthetic_e3()
    b = bootstrap_e3(d, s, "mu", budget=0.25, n_boot=30, seed=0).set_index("model")
    truth = d[d.method == "tq_v2_c"].groupby(["model", "kv_head"]).dkl.mean() < 1e-3
    for m, row in b.iterrows():
        frac = truth.xs(m).mean()
        assert row.win_lo <= frac <= row.win_hi and row.per_token_win_frac == pytest.approx(frac)
        assert row.gap_lo > 0.9 and row.n_seqs == 4
    t = bootstrap_e3(d, s, "mu", n_boot=10, test_models=["m0"]).set_index("model")
    assert t.loc["m0", "gap_lo"] > 0.9 and t.loc[["m1", "m2"], "gap_recovered_mu"].isna().all()


def test_log_objective_threshold_matches_brute_force():
    import numpy as np

    from kvrho.analysis import _fit_threshold

    rng = np.random.default_rng(3)
    for trial in range(20):
        groups = []
        for _ in range(3):
            n = int(rng.integers(5, 30))
            groups.append((np.round(rng.uniform(0, 1, n), 1), rng.lognormal(0, 1, n), rng.lognormal(0, 1, n)))
        allx = np.concatenate([x for x, _, _ in groups])
        vals = np.unique(allx)
        grid = np.concatenate([[vals[0] - 1], (vals[:-1] + vals[1:]) / 2, [vals[-1] + 1]])
        n_heads = sum(len(x) for x, _, _ in groups)
        best = None
        for sign in (1, -1):
            for tau in grid:
                loss = (
                    sum(
                        np.log(np.where(sign * (x - tau) > 0, p, s) / np.minimum(p, s)).sum()
                        for x, p, s in groups
                    )
                    / n_heads
                )
                if best is None or loss < best[0] - 1e-12:
                    best = (loss, tau, sign)
        assert _fit_threshold(groups, "log") == pytest.approx((best[1], best[2])), trial


def test_rule_variant_eval_factor_and_protocol():
    from kvrho.analysis import rule_variant_eval

    d, s = synthetic_e3()
    variants = {
        "v0": {"stat": "mu"},
        "v1": {"stat": "mu", "objective": "log"},
        "half": {"stat": "mu", "factor": 0.5},
    }
    r = rule_variant_eval(d, s, variants)
    assert len(r) == 3 * 3 * 2
    v0 = r[r.variant == "v0"]
    assert (v0.right_choice > 0.95).all() and (v0.rule_over_oracle < 1.05).all()
    half = r[r.variant == "half"].set_index(["test_model", "fold"])
    assert (half.threshold < v0.set_index(["test_model", "fold"]).threshold).all()
    only = rule_variant_eval(d, s, {"v0": {"stat": "mu"}}, test_models=["m1"])
    assert set(only.test_model) == {"m1"} and len(only) == 2


def test_calibrated_choice_recovers_oracle_when_heads_are_stable():
    from kvrho.analysis import calibrated_choice_eval

    d, s = synthetic_e3()
    r = calibrated_choice_eval(d, s, k=2)
    assert len(r) == 3 * 2 and (r.right_choice == 1.0).all() and (r.calibrated_over_oracle < 1.0 + 1e-9).all()
    one = calibrated_choice_eval(d, s, k=2, n_calib=1, models=["m0"])
    assert (one.n_calib == 1).all() and set(one.model) == {"m0"}


def test_subset_failure_profile_finds_concentrated_persistent_heads():
    import numpy as np

    from kvrho.analysis import subset_failure_profile

    rng = np.random.default_rng(0)
    level = rng.lognormal(-7, 1, 20)  # each head has its own stable error level...
    level[:2] = 1.0  # ...and heads 0 and 1 fail on every document
    rows = []
    for s in range(6):
        for h in range(20):
            v = level[h] * rng.lognormal(0, 0.1)
            rows.append(
                {
                    "model": "m",
                    "seq_idx": s,
                    "layer": 0,
                    "kv_head": h,
                    "method": "h2o",
                    "budget_frac": 0.25,
                    "dkl": v,
                }
            )
    p = subset_failure_profile(pd.DataFrame(rows), n_top=2).iloc[0]
    assert p.top_share > 0.95 and p.persistence > 0.5 and set(p.worst_heads[:2]) == {(0, 0), (0, 1)}


def test_additivity_profile_assignments_follow_the_profile_documents():
    import importlib.util
    from pathlib import Path

    from kvrho.analysis import head_choice_table

    path = Path(__file__).resolve().parents[1] / "scripts" / "e3_additivity.py"
    spec = importlib.util.spec_from_file_location("e3_additivity", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    d, s = synthetic_e3()
    s = s.rename(columns={"mu": "mu_ctx_0.25"})
    table = head_choice_table(d, s, 0.25)
    prof = {"profile_from_even": head_choice_table(d[d.seq_idx % 2 == 0], s[s.seq_idx % 2 == 0], 0.25)}
    a = (
        mod.assignments_for(table, "m0", 0.2, 1, 0.25, prof)
        .set_index(["assignment", "layer", "kv_head"])
        .method
    )
    assert (
        a.loc["profile_from_even"] == a.loc["oracle"]
    ).all()  # heads are stable, so the profile is the oracle
    assert (a.loc["rule"] == a.loc["oracle"]).all() and (a.loc["all_subset"] == "h2o").all()
