"""E2 training loop: resumable, with log-spaced snapshots for the E1 census of our own models.

    uv run python -m kvrho.train.train --config configs/e2_125m.yaml --arm qk_norm --lr 1e-3 --seed 0

Output directory (one per run): latest.pt (full resumable state, overwritten every ckpt_every steps),
snapshots/step{N}.pt (model weights + config at log-spaced steps), metrics.jsonl.
If the training loss becomes non-finite (divergence, e.g. at a high learning rate), the run stops, writes DIVERGED
(the step and loss) and a last metrics record with "diverged": true, and returns normally so a sweep can move on;
a later call on the same directory returns immediately instead of retrying.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import torch
import yaml

from .model import GPT, PRESETS, GPTConfig

ARMS = {
    "baseline": {"qk_norm": "none", "softcap": None},
    "qk_norm": {"qk_norm": "per_head", "softcap": None},
    "qk_norm_fixed": {"qk_norm": "per_head_fixed", "softcap": None},  # no learned gain: rho <= sqrt(head_dim)
    "softcap": {"qk_norm": "none", "softcap": 30.0},
}


@dataclass
class TrainConfig:
    preset: str = "125m"
    arm: str = "baseline"
    softcap: float = 30.0  # used by the softcap arm
    seq_len: int = 2048
    total_tokens: float = 2.5e9
    batch_tokens: int = 524288  # tokens per optimizer step
    micro_batch: int = 16  # sequences per forward pass
    lr: float = 6e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 700
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    eval_every: int = 250
    eval_batches: int = 20
    ckpt_every: int = 250
    n_snapshots: int = 16
    seed: int = 0
    data_dir: str = "data/fineweb_edu_gpt2"
    out_root: str = "checkpoints/e2"
    dtype: str = "bfloat16"
    compile: bool = True
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
    model_overrides: dict = field(default_factory=dict)  # e.g. tiny models in tests

    @property
    def name(self) -> str:
        return f"{self.preset}_{self.arm}_lr{self.lr:g}_s{self.seed}"

    @property
    def grad_accum(self) -> int:
        per_micro = self.micro_batch * self.seq_len
        assert self.batch_tokens % per_micro == 0, "batch_tokens must be a multiple of micro_batch * seq_len"
        return self.batch_tokens // per_micro

    @property
    def total_steps(self) -> int:
        return math.ceil(self.total_tokens / self.batch_tokens)

    def model_config(self) -> GPTConfig:
        arm = dict(ARMS[self.arm])
        if self.arm == "softcap":
            arm["softcap"] = self.softcap
        return GPTConfig(seq_len=self.seq_len, **PRESETS.get(self.preset, {}), **arm, **self.model_overrides)


# ---------- data ----------


class TokenSampler:
    """Random (seq_len + 1)-token windows from uint16 shards; the RNG state makes the data order resumable."""

    def __init__(self, data_dir: str | Path, split: str, seq_len: int, seed: int):
        files = sorted(Path(data_dir).glob(f"{split}_*.bin"))
        if not files:
            raise FileNotFoundError(f"no {split}_*.bin shards in {data_dir}")
        self.shards = [np.memmap(f, dtype=np.uint16, mode="r") for f in files]
        sizes = torch.tensor([len(s) - seq_len - 1 for s in self.shards], dtype=torch.float64)
        self.weights = sizes.clamp_min(0) / sizes.clamp_min(0).sum()
        self.seq_len = seq_len
        self.gen = torch.Generator().manual_seed(seed)

    def batch(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        shard_idx = torch.multinomial(self.weights, n, replacement=True, generator=self.gen)
        rows = []
        for i in shard_idx.tolist():
            start = torch.randint(len(self.shards[i]) - self.seq_len - 1, (1,), generator=self.gen).item()
            rows.append(torch.from_numpy(self.shards[i][start : start + self.seq_len + 1].astype(np.int64)))
        x = torch.stack(rows)
        return x[:, :-1], x[:, 1:]


# ---------- schedule ----------


def snapshot_steps(total_steps: int, n: int) -> set[int]:
    """Log-spaced steps (always including 0 and the last step) at which model snapshots are saved."""
    steps = {0, total_steps}
    for i in range(n - 1):
        steps.add(round(math.exp(math.log(total_steps) * i / max(1, n - 2))))
    return {s for s in steps if 0 <= s <= total_steps}


def lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.total_steps - cfg.warmup_steps)
    return cfg.lr * (
        cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    )


# ---------- training ----------


def make_optimizer(model: GPT, cfg: TrainConfig) -> torch.optim.Optimizer:
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]  # norm gains
    groups = [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=cfg.betas, fused=cfg.device.startswith("cuda"))


@torch.no_grad()
def evaluate(model, sampler: TokenSampler, cfg: TrainConfig, autocast) -> float:
    model.eval()
    losses = []
    for _ in range(cfg.eval_batches):
        x, y = sampler.batch(cfg.micro_batch)
        with autocast():
            losses.append(model(x.to(cfg.device), y.to(cfg.device))[1].item())
    model.train()
    return float(np.mean(losses))


def train(cfg: TrainConfig, max_steps: int | None = None) -> Path:
    """Train (or resume) one run. `max_steps` stops early (for tests); the schedule still uses total_steps."""
    out = Path(cfg.out_root) / cfg.name
    (out / "snapshots").mkdir(parents=True, exist_ok=True)
    if (out / "DIVERGED").exists():
        print(
            f"{cfg.name}: diverged earlier ({(out / 'DIVERGED').read_text().strip()}); skipping", flush=True
        )
        return out
    torch.manual_seed(cfg.seed)

    model = GPT(cfg.model_config()).to(cfg.device)
    opt = make_optimizer(model, cfg)
    train_data = TokenSampler(cfg.data_dir, "train", cfg.seq_len, cfg.seed)
    val_data = TokenSampler(cfg.data_dir, "val", cfg.seq_len, cfg.seed + 1)
    step = 0

    latest = out / "latest.pt"
    if latest.exists():
        state = torch.load(latest, map_location=cfg.device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        train_data.gen.set_state(state["train_gen"])
        val_data.gen.set_state(state["val_gen"])
        torch.set_rng_state(state["torch_rng"])
        step = state["step"]
    else:
        (out / "config.yaml").write_text(yaml.safe_dump(_jsonable(asdict(cfg))))

    fwd = torch.compile(model) if cfg.compile and cfg.device.startswith("cuda") else model
    dtype = getattr(torch, cfg.dtype)

    def autocast():
        return torch.autocast(
            device_type=cfg.device.split(":")[0], dtype=dtype, enabled=dtype != torch.float32
        )

    snaps = snapshot_steps(cfg.total_steps, cfg.n_snapshots)
    stop = cfg.total_steps if max_steps is None else min(cfg.total_steps, max_steps)
    metrics_path = out / "metrics.jsonl"

    model.train()
    while step < stop:
        if step in snaps:
            save_snapshot(model, cfg, out / "snapshots" / f"step{step}.pt", step)
        t0 = time.time()
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        loss_sum = 0.0
        for _ in range(cfg.grad_accum):
            x, y = train_data.batch(cfg.micro_batch)
            with autocast():
                _, loss = fwd(x.to(cfg.device), y.to(cfg.device))
            (loss / cfg.grad_accum).backward()
            loss_sum += loss.item() / cfg.grad_accum
        if not math.isfinite(loss_sum):
            note = f"step {step + 1}: loss {loss_sum}"
            with metrics_path.open("a") as log:
                log.write(json.dumps({"step": step + 1, "loss": loss_sum, "diverged": True}) + "\n")
            (out / "DIVERGED").write_text(note + "\n")
            print(f"{cfg.name}: diverged at {note}; stopping this run", flush=True)
            return out
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1

        rec = {
            "step": step,
            "tokens": step * cfg.batch_tokens,
            "loss": loss_sum,
            "lr": lr_at(step - 1, cfg),
            "grad_norm": grad_norm,
            "tok_per_s": cfg.batch_tokens / (time.time() - t0),
        }
        if step % cfg.eval_every == 0 or step == cfg.total_steps:
            rec["val_loss"] = evaluate(model, val_data, cfg, autocast)
        # open-append-close per step: SageMaker syncs checkpoint files to S3 when they are closed
        with metrics_path.open("a") as log:
            log.write(json.dumps(rec) + "\n")
        if step % cfg.ckpt_every == 0 or step == stop:
            torch.save(
                {
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "step": step,
                    "train_gen": train_data.gen.get_state(),
                    "val_gen": val_data.gen.get_state(),
                    "torch_rng": torch.get_rng_state(),
                },
                latest,
            )
    if step == cfg.total_steps and step in snaps:
        save_snapshot(model, cfg, out / "snapshots" / f"step{step}.pt", step)
    return out


def save_snapshot(model: GPT, cfg: TrainConfig, path: Path, step: int) -> None:
    if not path.exists():
        torch.save(
            {"model": model.state_dict(), "model_config": asdict(model.cfg), "step": step, "run": cfg.name},
            path,
        )


def load_snapshot(path: str | Path, device: str = "cpu") -> GPT:
    """Load an E2 snapshot for the E1 census (kvrho.capture.install works on the returned model)."""
    state = torch.load(path, map_location=device, weights_only=False)
    model = GPT(GPTConfig(**state["model_config"]))
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def config_from_dict(raw: dict) -> TrainConfig:
    """Build a TrainConfig from parsed YAML, coercing numbers. PyYAML (YAML 1.1) reads `2.5e9` as a string,
    since its float syntax needs a decimal point and a signed exponent."""
    raw = dict(raw)
    for f in fields(TrainConfig):
        if f.name not in raw or raw[f.name] is None:
            continue
        if f.type in ("float", float):
            raw[f.name] = float(raw[f.name])
        elif f.type in ("int", int):
            raw[f.name] = int(float(raw[f.name]))
    if "betas" in raw:
        raw["betas"] = tuple(float(b) for b in raw["betas"])
    return TrainConfig(**raw)


def _jsonable(d: dict) -> dict:
    return {k: list(v) if isinstance(v, tuple) else v for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--arm", choices=list(ARMS))
    ap.add_argument("--lr", type=float)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--data-dir", default=None, help="override data_dir (e.g. /opt/ml/input/data/tokens)")
    ap.add_argument("--out-root", default=None, help="override out_root (e.g. /opt/ml/checkpoints/e2)")
    args = ap.parse_args()
    raw = yaml.safe_load(Path(args.config).read_text())
    overrides = {
        "arm": args.arm,
        "lr": args.lr,
        "seed": args.seed,
        "data_dir": args.data_dir,
        "out_root": args.out_root,
    }
    raw.update({k: v for k, v in overrides.items() if v is not None})
    cfg = config_from_dict(raw)
    print(f"{cfg.name}: {cfg.total_steps} steps x {cfg.batch_tokens} tokens, grad_accum {cfg.grad_accum}")
    print(f"-> {train(cfg, args.max_steps)}")


if __name__ == "__main__":
    main()
