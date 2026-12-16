"""Evaluation text shared across experiments.

Held-out split: a FineWeb-Edu document is *eval* iff md5(id) % holdout_mod == 0. E2 data prep must drop
these documents so evaluation text never appears in our own models' training data.

The same documents are used for every model (each tokenized with its own tokenizer), so per-head statistics
are comparable across models and checkpoints.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

FINEWEB = ("HuggingFaceFW/fineweb-edu", "sample-10BT")


def is_holdout(doc_id: str, mod: int = 100) -> bool:
    return int(hashlib.md5(doc_id.encode()).hexdigest(), 16) % mod == 0


def holdout_docs(
    n_docs: int, min_tokens: int, mod: int = 100, cache_dir: str | Path = "data/eval"
) -> list[dict]:
    """First `n_docs` held-out FineWeb-Edu documents with >= min_tokens GPT-2 tokens. Cached as JSONL."""
    path = Path(cache_dir) / f"fineweb_edu_holdout_mod{mod}_min{min_tokens}_n{n_docs}.jsonl"
    if path.exists():
        return [json.loads(line) for line in path.read_text().splitlines()]

    from datasets import load_dataset

    docs = []
    for ex in load_dataset(*FINEWEB, split="train", streaming=True):
        if int(ex["token_count"]) >= min_tokens and is_holdout(ex["id"], mod):
            docs.append({"id": ex["id"], "text": ex["text"]})
            if len(docs) == n_docs:
                break
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(d) for d in docs))
    return docs


def tokenized_sequences(
    tokenizer, docs: list[dict], seq_len: int, n_seqs: int
) -> list[tuple[str, torch.Tensor]]:
    """(doc_id, input_ids [1, seq_len]) for the first n_seqs docs that reach seq_len tokens with this tokenizer."""
    out = []
    for d in docs:
        ids = tokenizer(
            d["text"], return_tensors="pt"
        ).input_ids  # tokenizer adds BOS iff the model expects it
        if ids.shape[1] >= seq_len:
            out.append((d["id"], ids[:, :seq_len]))
            if len(out) == n_seqs:
                return out
    raise ValueError(
        f"only {len(out)} of {n_seqs} documents reach {seq_len} tokens; raise n_docs or min_tokens"
    )
