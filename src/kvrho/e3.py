"""E3 predictor test, for one (model, sequence).

Two tables per sequence, joinable on (layer, kv_head):
    dkl:   one row per (head, method, seed, budget): delta-KL, bits stored, relative attention-output error
           (seed is <NA> for deterministic methods; randomized ones run once per configured seed)
    stats: one row per head: rho, Gamma variants, tail mass and exact oracle-subset error at each budget,
           computed from the same context and continuation queries (inputs to the T2 decision rule)
"""

from __future__ import annotations

import inspect
import random
from functools import partial

import pandas as pd
import torch

from .capture import install
from .census import CensusConfig, run_census
from .compressors import H2O, QJL, Exact, KernelHalving, TopKOracle, TurboQuant, UniformSubset
from .eval.dkl import per_head_dkl, per_head_dkl_fast

REGISTRY = {
    "Exact": Exact,
    "QJL": QJL,
    "TurboQuant": TurboQuant,
    "H2O": H2O,
    "TopKOracle": TopKOracle,
    "UniformSubset": UniformSubset,
    "KernelHalving": KernelHalving,
}


SEED_SEP = "@s"  # randomized methods are run once per seed under the key f"{name}@s{seed}"


def is_randomized(cls) -> bool:
    return "seed" in inspect.signature(cls.__init__).parameters


def build_methods(specs: list[dict], seeds=(0,)) -> dict:
    """[{name, cls, **kwargs}] -> {key: factory}. An Exact method (the noise floor) is always included.

    Randomized methods (those taking a `seed`) get one entry per seed, keyed f"{name}@s{seed}"; deterministic
    methods get one entry keyed by name. `split_method_seed` turns the keys back into (method, seed) columns.
    """
    methods = {}
    for s in specs:
        cls, kwargs = REGISTRY[s["cls"]], {k: v for k, v in s.items() if k not in ("name", "cls")}
        if is_randomized(cls) and "seed" not in kwargs:
            for seed in seeds:
                methods[f"{s['name']}{SEED_SEP}{seed}"] = partial(cls, seed=seed, **kwargs)
        else:
            methods[s["name"]] = partial(cls, **kwargs)
    if not any(s["cls"] == "Exact" for s in specs):
        methods = {"exact": Exact, **methods}
    return methods


def split_method_seed(df: pd.DataFrame) -> pd.DataFrame:
    """Split "name@sK" method keys into method="name", seed=K (seed is <NA> for deterministic methods)."""
    parts = df["method"].str.split(SEED_SEP, n=1, expand=True)
    seed = (
        pd.to_numeric(parts[1], errors="coerce") if 1 in parts.columns else pd.Series(pd.NA, index=df.index)
    )
    return df.assign(method=parts[0], seed=seed.astype("Int64"))


def global_heads(model, ids: torch.Tensor) -> list[tuple[int, int]]:
    """All (layer, kv_head) pairs on global-attention layers (sliding-window layers are skipped)."""
    tap = install(model)
    with torch.no_grad(), tap.capturing(positions=[0]):
        model(ids[:, :8])  # a few tokens suffice to see every layer's KV heads and window
    return [
        (layer, h)
        for layer, cap in sorted(tap.captures.items())
        if cap.sliding_window is None
        for h in range(cap.k.shape[0])
    ]


def select_heads(all_heads: list[tuple[int, int]], spec, seed: int = 0) -> list[tuple[int, int]]:
    """spec: "all", or {"sample": N}: N heads spread evenly over layers, random KV head within each layer."""
    if spec == "all":
        return all_heads
    n = spec["sample"]
    by_layer: dict[int, list[int]] = {}
    for layer, h in all_heads:
        by_layer.setdefault(layer, []).append(h)
    rng = random.Random(seed)
    layers = sorted(by_layer)
    chosen = []
    for i in range(n):
        layer = layers[i % len(layers)]
        remaining = [h for h in by_layer[layer] if (layer, h) not in chosen]
        if remaining:
            chosen.append((layer, rng.choice(remaining)))
    return sorted(chosen)


def has_kv_cache(model) -> bool:
    """HF models take a KV cache (fast harness); our E2 GPT models (kvrho.train.model) do not."""
    return not hasattr(model, "set_observer")


def load_model(mcfg: dict, cfg: dict, device: str):
    """(tokenizer, model) for one entry of an E3 config's `models` list.

    {id: <hf id>}: a Hugging Face model. {id: <name>, snapshot: <path>}: an E2 snapshot (kvrho.train.train), with
    the GPT-2 tokenizer it was trained with.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if mcfg.get("snapshot"):
        from .train.train import load_snapshot

        return AutoTokenizer.from_pretrained("gpt2"), load_snapshot(mcfg["snapshot"], device)
    dtype = getattr(torch, mcfg.get("model_dtype", cfg.get("model_dtype", "float32")))
    tok = AutoTokenizer.from_pretrained(mcfg["id"])
    model = AutoModelForCausalLM.from_pretrained(mcfg["id"], dtype=dtype, attn_implementation="sdpa")
    return tok, model.to(device).eval()


def run_sequence(
    model, ids: torch.Tensor, n_cont: int, heads, methods, budgets, calib_len: int = 256, device: str = "cpu"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    seq_len = ids.shape[1]
    n_ctx = seq_len - n_cont
    harness = per_head_dkl_fast if has_kv_cache(model) else per_head_dkl  # same output; fast needs a KV cache
    dkl = split_method_seed(harness(model, ids, n_ctx, heads, methods, budgets, calib_len))
    cfg = CensusConfig(seq_len=seq_len, n_query=n_cont, n_seqs=1, budgets=tuple(budgets), device=device)
    stats = run_census(model, [("seq", ids)], cfg, {})
    keep = set(heads)
    stats = stats[[(r.layer, r.kv_head) in keep for r in stats.itertuples()]].reset_index(drop=True)
    return dkl, stats.drop(columns=["seq_idx", "doc_id", "step"], errors="ignore")
