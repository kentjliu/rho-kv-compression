"""E2 trainer: model arms, the QK-norm rho bound, data shards, training, and exact resume."""

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from kvrho.capture import install
from kvrho.census import CensusConfig, run_census
from kvrho.train.data_prep import write_shards
from kvrho.train.model import GPT, PRESETS, GPTConfig
from kvrho.train.train import ARMS, TokenSampler, TrainConfig, load_snapshot, snapshot_steps, train

TINY = {"vocab_size": 96, "n_layer": 2, "n_head": 2, "d_model": 32}


def tiny(arm="baseline", backend="flex", seq_len=32):
    cfg = dict(ARMS[arm])
    if arm == "softcap":
        cfg["softcap"] = 2.0  # small cap so it binds on random weights
    return GPTConfig(seq_len=seq_len, attn_backend=backend, **TINY, **cfg)


def test_preset_sizes():
    with torch.device("meta"):
        n125 = GPT(GPTConfig(**PRESETS["125m"])).num_params()
        n350 = GPT(GPTConfig(**PRESETS["350m"])).num_params()
    assert 115e6 < n125 < 135e6 and 330e6 < n350 < 380e6


@pytest.mark.parametrize("arm", list(ARMS))
def test_flex_matches_eager(arm):
    torch.manual_seed(0)
    flex = GPT(tiny(arm, "flex")).eval()
    eager = GPT(tiny(arm, "eager")).eval()
    eager.load_state_dict(flex.state_dict())
    x = torch.randint(0, 96, (2, 32))
    with torch.no_grad():  # FlexAttention has no CPU backward; training on CPU uses the eager backend
        torch.testing.assert_close(flex(x)[0], eager(x)[0], rtol=1e-4, atol=1e-5)


def test_qk_norm_bounds_rho_by_gains():
    """Per-head RMSNorm gives ||q|| <= sqrt(d) ||g_q||_inf (RoPE preserves norms), so rho <= sqrt(d) g_q g_k."""
    torch.manual_seed(0)
    model = GPT(tiny("qk_norm")).eval()
    for block in model.blocks:
        block.attn.q_norm.weight.data.uniform_(0.5, 3.0)
        block.attn.k_norm.weight.data.uniform_(0.5, 3.0)
    tap = install(model)
    with torch.no_grad(), tap.capturing(positions=range(32)):
        model(torch.randint(0, 96, (1, 32)))
    d = model.cfg.head_dim
    for layer, cap in tap.captures.items():
        attn = model.blocks[layer].attn
        bound = math.sqrt(d) * attn.q_norm.weight.abs().max() * attn.k_norm.weight.abs().max()
        rho = cap.q.norm(dim=-1).max() * cap.k.norm(dim=-1).max()
        assert rho <= bound * (1 + 1e-4)


def test_census_runs_on_e2_model_and_records_softcap():
    torch.manual_seed(0)
    model = GPT(tiny("softcap", seq_len=48)).eval()
    tap = install(model)
    with torch.no_grad(), tap.capturing(positions=[47]):
        model(torch.randint(0, 96, (1, 48)))
    assert all(cap.softcap == 2.0 for cap in tap.captures.values())

    cfg = CensusConfig(seq_len=48, n_query=8, n_seqs=1, budgets=(0.1,), mmeb_iters=20, device="cpu")
    df = run_census(model, [("d0", torch.randint(0, 96, (1, 48)))], cfg, {"model": "tiny", "revision": None})
    assert len(df) == 2 * 2  # layers x heads


def test_write_shards_splits_val_and_train(tmp_path):
    docs = [list(range(i, i + 37)) for i in range(50)]  # 1850 tokens
    counts = write_shards(docs, tmp_path, max_tokens=1500, shard_tokens=400, val_tokens=300)
    assert counts == {"val": 300, "train": 1200}
    train_files = sorted(tmp_path.glob("train_*.bin"))
    assert [f.stat().st_size // 2 for f in train_files] == [400, 400, 400]
    allv = np.concatenate([np.fromfile(f, dtype=np.uint16) for f in sorted(tmp_path.glob("val_*.bin"))])
    assert allv.tolist() == [t for d in docs for t in d][:300]


def test_snapshot_steps_logspaced():
    s = sorted(snapshot_steps(4768, 16))
    assert s[0] == 0 and s[-1] == 4768 and 12 <= len(s) <= 17


@pytest.fixture
def shards(tmp_path):
    rng = np.random.default_rng(0)
    # A learnable sequence: repeating 0..95 pattern with noise-free structure.
    toks = np.tile(np.arange(96, dtype=np.uint16), 400)
    write_shards(
        [toks.tolist()], tmp_path / "data", max_tokens=len(toks), shard_tokens=10000, val_tokens=2000
    )
    return tmp_path, rng


def tiny_train_cfg(root, **kw):
    base = {
        "preset": "tiny",
        "seq_len": 32,
        "total_tokens": 32 * 4 * 40,
        "batch_tokens": 32 * 4,
        "micro_batch": 2,
        "lr": 3e-3,
        "warmup_steps": 5,
        "eval_every": 20,
        "eval_batches": 2,
        "ckpt_every": 5,
        "n_snapshots": 4,
        "data_dir": str(root / "data"),
        "out_root": str(root / "runs"),
        "dtype": "float32",
        "compile": False,
        "device": "cpu",
        "model_overrides": {**TINY, "attn_backend": "eager"},
    }
    return TrainConfig(**{**base, **kw})


def test_training_reduces_loss_and_saves_snapshots(shards):
    root, _ = shards
    out = train(tiny_train_cfg(root))
    import json

    recs = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert recs[-1]["loss"] < 0.75 * recs[0]["loss"]
    snaps = sorted(out.glob("snapshots/step*.pt"))
    assert any(p.name == "step0.pt" for p in snaps) and any(p.name == "step40.pt" for p in snaps)
    m = load_snapshot(out / "snapshots" / "step40.pt")
    assert isinstance(m, GPT)


def test_resume_is_exact(shards):
    root, _ = shards
    straight = train(tiny_train_cfg(root, out_root=str(root / "a")), max_steps=20)
    resumed_dir = root / "b"
    train(tiny_train_cfg(root, out_root=str(resumed_dir)), max_steps=10)
    resumed = train(tiny_train_cfg(root, out_root=str(resumed_dir)), max_steps=20)
    a = torch.load(straight / "latest.pt", weights_only=False)["model"]
    b = torch.load(resumed / "latest.pt", weights_only=False)["model"]
    for k in a:
        torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)


def test_token_sampler_shapes(shards):
    root, _ = shards
    x, y = TokenSampler(root / "data", "train", 32, seed=0).batch(3)
    assert x.shape == y.shape == (3, 32) and torch.equal(x[:, 1:], y[:, :-1])


def test_prepare_excludes_holdout_and_stops_at_budget(tmp_path):
    from datasets import Dataset
    from transformers import AutoTokenizer

    from kvrho.data import is_holdout
    from kvrho.train.data_prep import GPT2_EOT, prepare

    tok = AutoTokenizer.from_pretrained("gpt2")
    ids = [f"<urn:uuid:{i:08d}>" for i in range(400)]
    hold = [i for i in ids if is_holdout(i)]
    assert hold  # the fake corpus contains held-out docs
    texts = [f"document {i} " + ("word " * 20) for i in range(400)]
    ds = Dataset.from_dict({"id": ids, "text": texts, "token_count": [len(tok(t).input_ids) for t in texts]})
    counts = prepare(ds, tok, tmp_path, max_tokens=3000, shard_tokens=1000, val_tokens=500, num_proc=None)
    assert counts == {"val": 500, "train": 2500}

    allt = np.concatenate(
        [np.fromfile(f, dtype=np.uint16) for f in sorted(tmp_path.glob("val_*.bin"))]
        + [np.fromfile(f, dtype=np.uint16) for f in sorted(tmp_path.glob("train_*.bin"))]
    )
    decoded = tok.decode(allt.tolist())
    kept = [int(d.split()[1]) for d in decoded.split("<|endoftext|>") if d.strip().startswith("document")]
    assert kept == sorted(kept) and not set(kept) & {ids.index(h) for h in hold}
    assert (allt == GPT2_EOT).sum() >= 1


@pytest.mark.parametrize("path", ["configs/e2_125m.yaml", "configs/e2_350m.yaml", "configs/e2_calib.yaml"])
def test_real_e2_configs_load_with_numeric_types(path):
    import yaml

    from kvrho.train.train import config_from_dict

    cfg = config_from_dict(yaml.safe_load(Path(path).read_text()))
    assert (
        isinstance(cfg.total_tokens, float) and isinstance(cfg.lr, float) and isinstance(cfg.total_steps, int)
    )
    assert cfg.total_steps > 0 and cfg.grad_accum >= 1
    # scientific notation without a signed exponent is a string in YAML 1.1; the loader must still cope
    assert config_from_dict({"total_tokens": "2.5e9"}).total_tokens == 2.5e9


def test_e2_census_finds_snapshots_sorted_by_step(tmp_path):
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "run_e2_census.py"
    spec = importlib.util.spec_from_file_location("run_e2_census", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in ["step10.pt", "step2.pt", "step0.pt", "latest.pt", "step3.pt.tmp"]:
        (tmp_path / name).write_bytes(b"")
    assert [s for s, _ in mod.snapshot_files(tmp_path)] == [0, 2, 10]


def test_divergence_stops_run_cleanly_and_is_not_retried(shards, monkeypatch):
    import json

    root, _ = shards
    real_forward = GPT.forward
    calls = {"n": 0}

    def forward(self, idx, targets=None):
        logits, loss = real_forward(self, idx, targets)
        calls["n"] += 1
        if loss is not None and self.training and calls["n"] > 12:  # a few good steps, then NaN
            loss = loss * float("nan")
        return logits, loss

    monkeypatch.setattr(GPT, "forward", forward)
    cfg = tiny_train_cfg(root, out_root=str(root / "div"))
    out = train(cfg)  # returns normally instead of training on NaNs to the end
    recs = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert recs[-1]["diverged"] and all(math.isfinite(r["loss"]) for r in recs[:-1])
    assert (out / "DIVERGED").exists() and recs[-1]["step"] < cfg.total_steps
    n_before = calls["n"]
    assert train(cfg) == out and calls["n"] == n_before  # not retried


def test_fixed_qk_norm_caps_rho_at_sqrt_head_dim_and_has_no_gain():
    torch.manual_seed(0)
    model = GPT(tiny("qk_norm_fixed")).eval()
    assert not any("q_norm" in n or "k_norm" in n for n, _ in model.named_parameters())
    assert (
        GPT(tiny("qk_norm")).num_params() - model.num_params() == 2 * 2 * model.cfg.head_dim
    )  # 2 layers x q,k gains
    for block in model.blocks:  # large projections cannot raise rho: the norm removes the scale
        block.attn.qkv.weight.data *= 50
    tap = install(model)
    with torch.no_grad(), tap.capturing(positions=range(32)):
        model(torch.randint(0, 96, (1, 32)))
    d = model.cfg.head_dim
    for cap in tap.captures.values():
        rho = cap.q.norm(dim=-1).max() * cap.k.norm(dim=-1).max()  # q is scaled by 1/sqrt(d)
        assert rho <= math.sqrt(d) * (1 + 1e-4)


def test_fixed_qk_norm_trains_and_snapshot_round_trips(shards):
    root, _ = shards
    out = train(tiny_train_cfg(root, arm="qk_norm_fixed", out_root=str(root / "fixed")), max_steps=10)
    m = load_snapshot(out / "snapshots" / "step0.pt")
    assert m.cfg.qk_norm == "per_head_fixed"
