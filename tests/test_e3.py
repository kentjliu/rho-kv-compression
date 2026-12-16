"""E3 runner pieces on a tiny model."""

import torch

from kvrho.e3 import build_methods, global_heads, run_sequence, select_heads

from .test_dkl import N_CTX, SEQ, build


def test_build_methods_adds_noise_floor_and_expands_seeds():
    specs = [
        {"name": "tq", "cls": "TurboQuant", "b_v": 2, "center": True},
        {"name": "h2o", "cls": "H2O"},
        {"name": "fixed", "cls": "UniformSubset", "seed": 7},
    ]
    methods = build_methods(specs, seeds=[0, 1, 2])
    assert list(methods) == ["exact", "tq@s0", "tq@s1", "tq@s2", "h2o", "fixed"]
    assert methods["tq@s2"]().seed == 2 and methods["tq@s2"]().b_v == 2 and methods["tq@s2"]().center
    assert methods["fixed"]().seed == 7  # an explicit seed in the spec is respected, not expanded


def test_split_method_seed():
    import pandas as pd

    from kvrho.e3 import split_method_seed

    df = split_method_seed(pd.DataFrame({"method": ["exact", "tq@s0", "tq@s12", "h2o"]}))
    assert df.method.tolist() == ["exact", "tq", "tq", "h2o"]
    assert df.seed.tolist()[1:3] == [0, 12] and df.seed.isna().tolist() == [True, False, False, True]


def test_select_heads_spreads_over_layers():
    heads = [(layer, h) for layer in range(4) for h in range(8)]
    chosen = select_heads(heads, {"sample": 6})
    assert len(chosen) == 6 and len(set(chosen)) == 6
    assert sorted({layer for layer, _ in chosen}) == [0, 1, 2, 3]
    assert select_heads(heads, "all") == heads


def test_global_heads_skips_sliding_layers():
    model, ids = build("gemma3_sliding")
    heads = global_heads(model, ids)
    assert heads and len(heads) < 4 * 2  # 4 layers x 2 kv heads, some sliding


def test_run_sequence_tables_join():
    model, ids = build("llama_gqa")
    heads = [(0, 1), (2, 0)]
    specs = [
        {"name": "h2o", "cls": "H2O"},
        {"name": "topk", "cls": "TopKOracle"},
        {"name": "u", "cls": "UniformSubset"},
    ]
    methods = build_methods(specs, seeds=[0, 1])
    dkl, stats = run_sequence(model, ids, SEQ - N_CTX, heads, methods, [0.25], calib_len=32)
    assert len(dkl) == 2 * (3 + 2) and len(stats) == 2  # exact, h2o, topk + uniform x 2 seeds
    u = dkl[dkl.method == "u"]
    assert sorted(u.seed.unique().tolist()) == [0, 1]
    assert u.groupby("layer").dkl.nunique().min() == 2  # different seeds keep different tokens
    assert {"rho_centered", "gamma_centered_mean", "sub_err_0.25", "mu_0.25"} <= set(stats.columns)
    merged = dkl.merge(stats, on=["layer", "kv_head"])
    assert len(merged) == len(dkl) and merged.op_err_rel.notna().all()
    assert (dkl[dkl.method == "exact"].dkl.abs() < 1e-9).all() and torch.isfinite(
        torch.tensor(dkl.dkl.values)
    ).all()


def test_run_sequence_on_softcap_e2_model_uses_reference_harness():
    from kvrho.e3 import has_kv_cache

    from .test_dkl import softcap_e2_model

    model, ids = softcap_e2_model()
    assert not has_kv_cache(model)
    specs = [{"name": "h2o", "cls": "H2O"}, {"name": "tq", "cls": "TurboQuant", "b_v": 4, "center": True}]
    dkl, stats = run_sequence(model, ids, SEQ - N_CTX, [(0, 0), (1, 1)], build_methods(specs), [0.5], 32)
    assert (dkl[dkl.method == "exact"].dkl.abs() < 1e-9).all()
    assert dkl.dkl.notna().all() and (dkl.dkl > -1e-12).all()  # exact is round-off around 0
    assert (stats.logit_spread_capped_med <= 2 * model.cfg.softcap).all()
    assert (stats.logit_spread_med > stats.logit_spread_capped_med).all()  # the cap binds on this model


def test_load_model_from_e2_snapshot(tmp_path):
    from kvrho.e3 import load_model
    from kvrho.train.model import GPT, GPTConfig
    from kvrho.train.train import TrainConfig, save_snapshot

    model = GPT(GPTConfig(vocab_size=96, n_layer=2, n_head=2, d_model=32, seq_len=SEQ, softcap=30.0))
    save_snapshot(model, TrainConfig(), tmp_path / "step7.pt", 7)
    tok, loaded = load_model({"id": "e2-tiny", "snapshot": str(tmp_path / "step7.pt")}, {}, "cpu")
    assert loaded.cfg.softcap == 30.0 and tok.name_or_path == "gpt2"
    for p, q in zip(model.parameters(), loaded.parameters(), strict=True):
        assert torch.equal(p, q)
