"""FineWeb-Edu -> GPT-2 token shards for E2, excluding the held-out evaluation documents.

Shards are raw little-endian uint16 token arrays (`{split}_{index:04d}.bin`); each document is followed by
the end-of-text token. The first `val_tokens` tokens go to the validation split.

    uv run python -m kvrho.train.data_prep --out data/fineweb_edu_gpt2 --tokens 7.2e9 --num-proc 32
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from kvrho.data import FINEWEB, is_holdout

GPT2_EOT = 50256


class ShardWriter:
    """Buffers tokens per split and writes fixed-size uint16 shards."""

    def __init__(self, out_dir: str | Path, shard_tokens: int):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.shard_tokens = shard_tokens
        self.bufs: dict[str, list[np.ndarray]] = {"val": [], "train": []}
        self.fill = {"val": 0, "train": 0}
        self.index = {"val": 0, "train": 0}
        self.counts = {"val": 0, "train": 0}

    def write(self, split: str, arr: np.ndarray) -> None:
        while arr.size:
            take = min(arr.size, self.shard_tokens - self.fill[split])
            self.bufs[split].append(arr[:take])
            self.fill[split] += take
            arr = arr[take:]
            if self.fill[split] == self.shard_tokens:
                self._flush(split)

    def _flush(self, split: str) -> None:
        if self.fill[split]:
            name = f"{split}_{self.index[split]:04d}.bin"
            np.concatenate(self.bufs[split]).tofile(self.out / name)
            self.counts[split] += self.fill[split]
            print(f"wrote {name}: {self.counts[split] / 1e9:.3f}B {split} tokens so far", flush=True)
            self.index[split] += 1
            self.bufs[split], self.fill[split] = [], 0

    def close(self) -> dict[str, int]:
        for split in self.bufs:
            self._flush(split)
        return self.counts


def write_shards(
    token_lists: Iterable[list[int]], out_dir: str | Path, max_tokens: int, shard_tokens: int, val_tokens: int
) -> dict[str, int]:
    """Stream token lists (one per document, EOT appended): the first val_tokens go to val, the rest to train."""
    writer, total = ShardWriter(out_dir, shard_tokens), 0
    for toks in token_lists:
        arr = np.asarray(toks, dtype=np.uint16)[: max_tokens - total]
        while arr.size:
            take = min(arr.size, val_tokens - total) if total < val_tokens else arr.size
            writer.write("val" if total < val_tokens else "train", arr[:take])
            arr, total = arr[take:], total + take
        if total >= max_tokens:
            break
    return writer.close()


def prepare(
    ds,
    tokenizer,
    out_dir,
    max_tokens: int,
    shard_tokens: int,
    val_tokens: int,
    num_proc: int | None = None,
    batch_size: int = 1000,
) -> dict[str, int]:
    """Filter out held-out docs, tokenize (GPT-2 + EOT per doc), and write shards. Works on a Dataset (full
    download; parallel with num_proc) or an IterableDataset (streaming)."""
    from datasets import Features, IterableDataset, Sequence, Value

    streaming = isinstance(ds, IterableDataset)
    kw = {} if streaming or not num_proc else {"num_proc": num_proc}
    ds = ds.filter(lambda r: not is_holdout(r["id"]), **kw)
    if not streaming and "token_count" in ds.column_names:
        # Tokenize only the documents we need: FineWeb-Edu reports GPT-2 token counts (+1 for EOT).
        counts = np.asarray(ds["token_count"], dtype=np.int64) + 1
        ds = ds.select(range(min(len(ds), int(np.searchsorted(np.cumsum(counts), max_tokens)) + 1)))

    def encode(batch):
        return {"ids": [ids + [GPT2_EOT] for ids in tokenizer(batch["text"]).input_ids]}

    if (
        not streaming
    ):  # store ids as uint16 (like the shards) instead of int64: ~14 GB of cache instead of ~58 GB
        kw["features"] = Features({"ids": Sequence(Value("uint16"))})
    ds = ds.map(encode, batched=True, remove_columns=list(ds.column_names or []), **kw)

    def docs():
        for b in ds.iter(batch_size=batch_size):
            yield from b["ids"]

    return write_shards(docs(), out_dir, max_tokens, shard_tokens, val_tokens)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/fineweb_edu_gpt2")
    ap.add_argument("--tokens", type=float, default=7.2e9, help="total tokens to write (train + val)")
    ap.add_argument("--val-tokens", type=float, default=1e7)
    ap.add_argument("--shard-tokens", type=float, default=1e8)
    ap.add_argument("--num-proc", type=int, default=8)
    ap.add_argument("--streaming", action="store_true", help="no full download (slow; for small runs)")
    args = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.model_max_length = 10**9  # documents are split into shards later; silence the length warning
    ds = load_dataset(*FINEWEB, split="train", streaming=args.streaming)
    counts = prepare(
        ds,
        tok,
        args.out,
        int(args.tokens),
        int(args.shard_tokens),
        int(args.val_tokens),
        num_proc=None if args.streaming else args.num_proc,
    )
    print(counts, flush=True)
    if args.streaming:
        # datasets' streaming prefetch threads can keep the interpreter alive after we stop reading;
        # exit explicitly so a cloud job doesn't hang (and bill) after the shards are written.
        os._exit(0)


if __name__ == "__main__":
    main()
