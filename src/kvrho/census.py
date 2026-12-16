"""E1 census: per-head statistics for one (model, revision).

Protocol (prefill-then-continuation, as in E3): for each evaluation sequence of seq_len tokens, the cache is
the first n_ctx = seq_len - n_query tokens and the queries are the last n_query positions. Statistics are
computed per layer on `device` as each layer runs, so no layer's full cache is kept in memory.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .capture import install
from .stats import head_stats
from .storage.hub import parse_step


@dataclass
class CensusConfig:
    seq_len: int = 2048
    n_query: int = 64
    n_seqs: int = 8
    budgets: tuple[float, ...] = (0.01, 0.05, 0.10, 0.25)
    mmeb_iters: int = 500
    model_dtype: str = "float32"  # use bfloat16 for >= ~3B models; stats are always fp32
    # Audit each revision's weight files against the other revisions and load only files unique to it (see
    # storage.hub.choose_weight_files). Needed for Pythia: e.g. Pythia-2.8B branches carry stale weight copies.
    verify_weights: bool = False
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")


def load(model_id: str, revision: str | None, cfg: CensusConfig, weight_files: list[str] | None = None):
    """Load a checkpoint. With weight_files, download exactly those weight files (plus config/tokenizer files)
    and load from that snapshot, so transformers cannot pick a different (possibly stale) weight file."""
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    kw = {"dtype": getattr(torch, cfg.model_dtype), "attn_implementation": "sdpa"}
    if weight_files is None:
        model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, **kw)
    else:
        from huggingface_hub import snapshot_download

        index = ["model.safetensors.index.json"] if weight_files[0].startswith("model-") else []
        index += ["pytorch_model.bin.index.json"] if weight_files[0].startswith("pytorch_model-") else []
        local = snapshot_download(
            model_id,
            revision=revision,
            allow_patterns=[*weight_files, *index, "config.json", "generation_config.json"],
        )
        model = AutoModelForCausalLM.from_pretrained(
            local, use_safetensors=weight_files[0].endswith(".safetensors"), **kw
        )
    return tok, model.to(cfg.device).eval()


def weights_fingerprint(model) -> str:
    """Short hash of the loaded weights, so two checkpoints that are secretly the same model can be detected.

    Hashes a strided sample from every parameter tensor (cheap, and any real training step changes it).
    """
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        flat = p.detach().reshape(-1)
        sample = flat[:: max(1, flat.numel() // 4096)].float().cpu().numpy().tobytes()
        h.update(name.encode())
        h.update(sample)
    return h.hexdigest()[:16]


def run_census(model, sequences, cfg: CensusConfig, meta: dict) -> pd.DataFrame:
    """sequences: [(doc_id, input_ids [1, seq_len])]. Returns one row per (sequence, layer, kv_head)."""
    tap = install(model)
    n_ctx = cfg.seq_len - cfg.n_query
    rows = []
    for seq_idx, (doc_id, ids) in enumerate(sequences):

        def on_layer(cap, seq_idx=seq_idx, doc_id=doc_id):
            if cap.sliding_window is not None:
                return  # local layers keep only a short window; not part of the long-cache question
            Q, K, V = cap.grouped(upto=n_ctx)
            stats = head_stats(Q, K, V, cfg.budgets, cfg.mmeb_iters, cap.softcap)
            for h in range(K.shape[0]):
                row = {"seq_idx": seq_idx, "doc_id": doc_id, "layer": cap.layer, "kv_head": h}
                row.update({k: v[h].item() for k, v in stats.items()})
                rows.append(row)

        with (
            torch.no_grad(),
            tap.capturing(positions=range(n_ctx, cfg.seq_len), device=cfg.device, callback=on_layer),
        ):
            model(ids.to(cfg.device))

    df = pd.DataFrame(rows)
    for k, v in meta.items():
        df[k] = v
    df["n_ctx"], df["n_query"] = n_ctx, cfg.n_query
    df["step"] = parse_step(meta.get("revision") or "") if meta.get("revision") else None
    return df
