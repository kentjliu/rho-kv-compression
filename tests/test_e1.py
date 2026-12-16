"""E1 pipeline pieces: batched stats, checkpoint selection, held-out split, and census on a tiny model."""

import torch
from transformers import AutoModelForCausalLM, LlamaConfig

from kvrho.census import CensusConfig, run_census
from kvrho.data import is_holdout
from kvrho.stats import centered_rho, gamma_normalized, head_stats, logit_spread, oracle_tail_mass, raw_rho
from kvrho.storage.hub import logspaced_revisions, parse_step

from .conftest import make_head


def test_batched_stats_match_per_head():
    heads = [make_head(n=64, d=16, L=8, seed=s) for s in range(3)]
    Q, K, V = (torch.stack(x) for x in zip(*heads, strict=True))
    batched = head_stats(Q, K, V, budgets=(0.1,), iters=300)
    for h, (q, k, v) in enumerate(heads):
        assert torch.isclose(batched["rho_raw"][h], raw_rho(q, k))
        assert torch.isclose(batched["rho_centered"][h], centered_rho(q, k, iters=300))
        assert torch.isclose(batched["gamma_norm_mean"][h], gamma_normalized(q, k, v).mean())
        assert torch.isclose(batched["logit_spread_med"][h], logit_spread(q, k).median())
        assert torch.isclose(batched["mu_0.1"][h], oracle_tail_mass(q, k, 0.1))


def test_oracle_tail_mass_decreases_with_budget():
    Q, K, _ = make_head(n=128, d=16, L=8, q_scale=4.0, seed=7)
    mus = [oracle_tail_mass(Q, K, f).item() for f in (0.01, 0.1, 0.5, 1.0)]
    assert mus == sorted(mus, reverse=True) and abs(mus[-1]) < 1e-9


def test_logspaced_revisions():
    pythia = (
        ["main", "step0"] + [f"step{2**i}" for i in range(10)] + [f"step{k * 1000}" for k in range(1, 144)]
    )
    chosen = logspaced_revisions(pythia, n=16)
    steps = [parse_step(r) for r in chosen]
    assert steps[0] == 0 and steps[-1] == 143000 and 12 <= len(chosen) <= 17
    assert steps == sorted(steps)

    olmo = [
        "main",
        "stage1-step0-tokens0B",
        "stage1-step1000-tokens2B",
        "stage2-ingredient1-step500-tokens1B",
        "stage1-step900000-tokens1888B",
    ]
    assert all("stage1" in r for r in logspaced_revisions(olmo, n=4, include="stage1"))


def test_holdout_is_deterministic_and_about_one_percent():
    ids = [f"<urn:uuid:{i:08d}>" for i in range(20000)]
    frac = sum(is_holdout(i) for i in ids) / len(ids)
    assert 0.007 < frac < 0.013
    assert [is_holdout(i) for i in ids[:100]] == [is_holdout(i) for i in ids[:100]]


def test_census_on_tiny_model():
    torch.manual_seed(0)
    cfg_m = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    model = AutoModelForCausalLM.from_config(cfg_m, attn_implementation="sdpa").eval()
    cfg = CensusConfig(seq_len=48, n_query=8, n_seqs=2, budgets=(0.1,), mmeb_iters=50, device="cpu")
    seqs = [(f"doc{i}", torch.randint(0, 128, (1, 48))) for i in range(2)]
    df = run_census(model, seqs, cfg, {"model": "tiny", "revision": "step100"})

    assert len(df) == 2 * 3 * 2  # sequences x layers x kv_heads
    assert (df.step == 100).all() and (df.n_ctx == 40).all()
    assert (df.rho_centered <= df.rho_raw * 2 + 1e-6).all()
    assert df.notna().all().all()


def test_weights_fingerprint_detects_identical_and_changed_weights():
    from kvrho.census import weights_fingerprint

    cfg_m = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=64,
    )
    torch.manual_seed(0)
    a = AutoModelForCausalLM.from_config(cfg_m)
    torch.manual_seed(0)
    b = AutoModelForCausalLM.from_config(cfg_m)
    assert weights_fingerprint(a) == weights_fingerprint(b)
    with torch.no_grad():
        next(b.parameters()).add_(1e-3)
    assert weights_fingerprint(a) != weights_fingerprint(b)


def test_choose_weight_files_skips_stale_copies():
    from kvrho.storage.hub import choose_weight_files

    hashes = {  # mimics Pythia-2.8B: a stale single file on every branch, real shards on early branches
        "step0": {"st_single": "STALE", "st_shards": "s0", "bin_single": "BIN"},
        "step1": {"st_single": "STALE", "st_shards": "s1", "bin_single": "BIN"},
        "step26000": {"st_single": "STALE", "bin_single": "BIN"},
        "step61000": {"st_single": "LATE", "bin_single": "LATEBIN"},
        "step143000": {"st_single": "LATE", "bin_single": "LATEBIN"},
    }
    assert choose_weight_files(hashes) == {
        "step0": "st_shards",
        "step1": "st_shards",
        "step26000": None,
        "step61000": None,
        "step143000": None,
    }


def test_choose_weight_files_allows_identical_early_steps():
    from kvrho.storage.hub import choose_weight_files

    hashes = {"step0": {"st_single": "A"}, "step1": {"st_single": "A"}, "step1000": {"st_single": "B"}}
    assert choose_weight_files(hashes) == {
        "step0": "st_single",
        "step1": "st_single",
        "step1000": "st_single",
    }
