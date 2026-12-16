# kv-rho-census

Code for *How Large Is ρ, and Does It Matter? Query Norms, Data-Dependent Bounds, and the Choice of KV-Cache Compressor* (COMS 6998: Algorithms in LLMs, Fall 2026). Kent Liu, Srirag Tatavarti.

- **E1, census:** per-head raw and centered ρ, Γ̄ and μ̄_T across Pythia and OLMo-2 checkpoints and scales.
- **E2, controlled pairs:** 125M models trained in three arms (baseline, QK-norm, logit soft-cap 30) at lr 6e-4,
  plus a baseline / QK-norm pair at lr 3e-3.
- **E3, predictor test:** per-head ΔKL at equal bits for QJL, TurboQuant, H2O + sinks, random subsets, and a simplified
  coreset; threshold rules on per-head statistics and per-model profiles, compared against a per-head oracle.

The write-up is the final report (COMS 6998, December 2026); this repository reproduces its results.

## Setup

```bash
uv sync            # creates .venv with Python 3.12 and pinned dependencies
uv run pytest      # synthetic checks of QJL, T1, T2, bit accounting, and stats
```

## Reproducing the report

Every number and figure in the final report comes from parquet/JSONL outputs that the jobs below write to S3 under
`s3://<bucket>/<prefix>/runs/<run>/`. Our saved outputs live in a private bucket and are not published, so to
reproduce from scratch, run step 2 with your own AWS account (fill in `configs/aws.yaml`), then step 1 rebuilds all
tables and figures from those outputs on a laptop (no GPU).

### 1. Tables and figures from saved outputs (CPU, minutes)

```bash
P="uv run --extra aws python scripts/aws/pull.py"
$P --run e1    --dest outputs/aws/e1    --include .parquet        # E1 census       -> outputs/aws/e1/outputs/e1/
$P --run e3    --dest outputs/aws/e3    --include .parquet        # E3 public models, joint tests -> outputs/aws/e3/outputs/
$P --run e3-e2 --dest outputs/aws/e3-e2 --include .parquet        # E3 on our E2 models -> outputs/aws/e3-e2/outputs/e3_e2/
$P --run e2-125m-lr6e-4 --dest outputs/aws/e2-125m-lr6e-4 --include metrics.jsonl   # E2 training curves
$P --run e2-125m-lr3e-3 --dest outputs/aws/e2-125m-lr3e-3 --include metrics.jsonl

# E2 rho census: needs the 16 snapshots per run (~0.5 GB each), then ~30 s per snapshot on a laptop CPU
$P --run e2-125m-lr6e-4 --dest checkpoints/e2-lr6e-4 --include snapshots/
$P --run e2-125m-lr3e-3 --dest checkpoints/e2-lr3e-3 --include snapshots/
uv run python scripts/run_e2_census.py --config configs/e1.yaml --out-dir outputs/e2_census \
    --snapshots baseline=checkpoints/e2-lr6e-4/e2/125m_baseline_lr0.0006_s0/snapshots \
    --snapshots qk_norm=checkpoints/e2-lr6e-4/e2/125m_qk_norm_lr0.0006_s0/snapshots \
    --snapshots softcap=checkpoints/e2-lr6e-4/e2/125m_softcap_lr0.0006_s0/snapshots \
    --snapshots baseline_lr3e-3=checkpoints/e2-lr3e-3/e2/125m_baseline_lr0.003_s0/snapshots \
    --snapshots qk_norm_lr3e-3=checkpoints/e2-lr3e-3/e2/125m_qk_norm_lr0.003_s0/snapshots

# Tables (Markdown, written to outputs/analysis/) and figures (reports/figures/final/)
E2DIR=outputs/aws/e3-e2/outputs/e3_e2
uv run python scripts/e3_robustness.py   --e3-dir outputs/aws/e3/outputs/e3 --e2-dir $E2DIR
uv run python scripts/e3_failure_heads.py --e3-dir outputs/aws/e3/outputs/e3 --e2-dir $E2DIR
uv run python scripts/e3_rule_variants.py --e3-dir outputs/aws/e3/outputs/e3 --e2-dir $E2DIR
uv run python scripts/make_figures.py
```

| Result in the report | Produced by | Inputs |
|---|---|---|
| E1 ρ table and E1 figures (`reports/figures/e1_*`) | `notebooks/progress_report_figures.ipynb` (`kvrho.analysis.load_e1`, `e1_by_checkpoint`) | `outputs/aws/e1/outputs/e1` |
| E2 loss table | `metrics.jsonl` per run (`val_loss` every 250 steps) | E2 training runs |
| E2 ρ / spread table, `e2_rho_and_spread_over_training`, `e2_vs_public_rho_over_tokens` | `scripts/make_figures.py` | `outputs/e2_census`, E1 outputs |
| E3 per-token wins, medians, predictors, `e3_winner_vs_tailmass` | `kvrho.analysis.winner_table`, `make_figures.py` | E3 outputs |
| Rules on held-out models and documents, bootstrap intervals | `scripts/e3_robustness.py` | E3 outputs (+ E2-model E3 outputs) |
| Rule variants V0–V3 (pre-registered; verdict, thresholds, factor sweep, E2 transfer) | `scripts/e3_rule_variants.py` | E3 outputs (+ `seq<i>_ctxq.parquet` for V3) |
| Where H2O fails, per-model profiles, `h2o_error_concentration`, `e3_rules_vs_calibration` | `scripts/e3_failure_heads.py`, `make_figures.py` | E3 outputs |
| Joint test (all heads at once), additivity, `e3_joint_test` | `kvrho.analysis.load_multihead`, `additivity_table`, `make_figures.py` | `outputs/aws/e3/outputs/e3_multihead_12`, `e3_multihead_12_v1` |
| Peaked vs diffuse attention in two OLMo-2-1B heads, `attention_peaked_vs_flat` (presentation) | `scripts/attention_shape_figure.py` (recomputes attention on CPU; checks tail mass against E3) | OLMo-2-1B weights, E3 outputs |

### 2. Rerunning the experiments (SageMaker GPU jobs)

Launch commands use `L="uv run --extra aws python scripts/aws/launch.py"` (dry run unless `--submit`); each job's
`/opt/ml/checkpoints` syncs to `runs/<run>/`. Times are billed hours on the instances we used.

| Experiment | `--run` | Command inside the job | Instance | Time |
|---|---|---|---|---|
| E1 census (Pythia 70M–6.9B, OLMo-2 1B/7B) | `e1` | `python scripts/run_e1.py --config configs/e1.yaml --purge-cache --out-dir /opt/ml/checkpoints/outputs/e1` | `ml.g5.2xlarge` | ~3.0 h |
| E2 data (7.19B GPT-2 tokens, held-out docs removed) | `data` | `python -m kvrho.train.data_prep --out /opt/ml/checkpoints/fineweb_edu_gpt2 --num-proc 30` | `ml.c6i.8xlarge` (CPU) | 0.6 h |
| E2 training, lr 6e-4 | `e2-125m-lr6e-4` | `for arm in baseline qk_norm softcap; do python -m kvrho.train.train --config configs/e2_125m.yaml --arm $arm --data-dir /opt/ml/input/data/tokens --out-root /opt/ml/checkpoints/e2 \|\| exit 1; done` (via `bash -c`, with `--input tokens=s3://…/runs/data/fineweb_edu_gpt2/`) | `ml.g5.2xlarge` | 42.6 h |
| E2 training, lr 3e-3 | `e2-125m-lr3e-3` | same, arms `baseline qk_norm`, plus `--lr 3e-3` | `ml.g5.2xlarge` | 28.4 h |
| E3 public models (12 sequences) | `e3` | `python scripts/e3_context_stats.py --config configs/e3_small.yaml --config configs/e3_family2.yaml --n-seqs 12 --out-dir /opt/ml/checkpoints/outputs/e3`, then `python scripts/run_e3.py --config configs/e3_small.yaml --n-seqs 12 --out-dir …` and the same for `configs/e3_family2.yaml`; V3 statistic: `e3_context_stats.py … --quantiles 0.9` | `ml.g6.2xlarge` (first 4 sequences on `ml.g5.2xlarge`) | ~7.5 h |
| E3 on our E2 models | `e3-e2` | stage each run's `snapshots/step4769.pt` to `runs/<e2 run>/e2_final/<arm>/step4769.pt`; with `--input e2final=s3://…/runs/<e2 run>/e2_final/`: `e3_context_stats.py` then `run_e3.py` with `configs/e3_e2.yaml --n-seqs 12` (lr 6e-4) or `configs/e3_e2_lr3e-3.yaml` (lr 3e-3), `--out-dir /opt/ml/checkpoints/outputs/e3_e2` | `ml.g6.2xlarge` | 3–4.5 h each |
| Joint test, original rule | `e3` | `python scripts/e3_additivity.py --config configs/e3_small.yaml --config configs/e3_family2.yaml --n-seqs 12 --e3-dir /opt/ml/checkpoints/outputs/e3 --out-dir /opt/ml/checkpoints/outputs/e3_multihead_12` | `ml.g6.2xlarge` | ~7 min |
| Joint test, head-weighted rule + profiles | `e3` | same with `--objective log --profiles --out-dir /opt/ml/checkpoints/outputs/e3_multihead_12_v1` | `ml.g6.2xlarge` | ~7 min |

All randomized compressors use fixed seeds (0, 1, 2) and the evaluation documents are fixed (held-out FineWeb-Edu,
`md5(id) % 100 == 0`), so reruns reproduce the outputs up to GPU floating-point noise; the `exact` method's ΔKL
(≤ 2e-9) bounds that noise. Total cloud cost for everything above was about $130.

## E1 census

```bash
uv run python scripts/run_e1.py --config configs/e1_smoke.yaml               # small CPU run
uv run python scripts/run_e1.py --config configs/e1.yaml --dry-run          # list checkpoints
uv run python scripts/run_e1.py --config configs/e1.yaml --purge-cache      # full run (GPU); resumable
```

Each (model, checkpoint) writes `outputs/e1/<model>/<revision>.parquet`, with one row per (sequence, layer, KV head):
raw and centered ρ, norms, logit spread, normalized Γ̄, and oracle tail mass μ̄ at each budget. The evaluation text
is held-out FineWeb-Edu (md5(id) % 100 == 0), and E2 training must exclude it.

## E3 predictor test

```bash
uv run python scripts/run_e3.py --config configs/e3_smoke.yaml    # small CPU run
uv run python scripts/run_e3.py --config configs/e3_small.yaml           # Qwen2.5-1.5B/3B: fits an A10G in fp32
uv run python scripts/run_e3.py --config configs/e3.yaml --only Qwen2.5-7B # 7-8B models: needs ~48 GB (L40S)
```

For each (model, sequence), it writes `seq<i>_dkl.parquet` (per head × method × seed × budget: ΔKL, bits,
relative attention-output error; randomized methods run once per entry in `seeds`, deterministic ones have
`seed` = NA) and `seq<i>_stats.parquet` (per head: ρ, Γ variants, tail mass and exact oracle-subset
error at each budget, all on the same context). Join the two on `(layer, kv_head)`. An `exact` method is always
included as the numerical noise floor. Run in fp32, because the bf16 floor is far above the effects we compare.

## E2 training

```bash
uv run python -m kvrho.train.data_prep --out data/fineweb_edu_gpt2 --tokens 7.2e9 --num-proc 32   # once
uv run python -m kvrho.train.train --config configs/e2_125m.yaml --arm qk_norm --lr 6e-4 --seed 0
```

The arms are `baseline`, `qk_norm` (per-head RMSNorm on q and k) and `softcap` (c·tanh(s/c) on the logits,
c = 30 by default). Runs resume from `latest.pt` and save log-spaced snapshots in `snapshots/`, which the E1
census can load with `kvrho.train.train.load_snapshot`.

## AWS (SageMaker)

Jobs run the **committed** HEAD: the launcher uploads `git archive HEAD`, and inside the job `uv sync --frozen`
rebuilds the locked environment. Anything a job writes under `/opt/ml/checkpoints` is synced to
`s3://<bucket>/<prefix>/runs/<run>/` and restored at the start of the next job with the same `--run`, so the
resumable scripts continue where they stopped.

One-time setup (fill in `configs/aws.yaml` with your own values):
1. An S3 bucket: private, encrypted, with SageMaker's own output expiring after 30 days
   (`scripts/aws/iam/bucket-lifecycle.json`).
2. A SageMaker execution role: assumable only by SageMaker. It can read/write only that bucket, write
   `/aws/sagemaker/*` logs and metrics, and pull AWS's training images (`scripts/aws/iam/trust.json`,
   `exec-policy.json`; replace `<BUCKET>` and `<ACCOUNT_ID>`).
3. GPU quota: SageMaker training-job quotas are per instance type. We used `ml.g5.2xlarge` (1× A10G 24 GB) and
   `ml.g6.2xlarge` (1× L4 24 GB), one job of each type at a time.

```bash
L="uv run --extra aws python scripts/aws/launch.py"   # dry run by default; add --submit to launch

# E1: first job (pythia-160m)
$L --run e1 -- python scripts/run_e1.py --config configs/e1.yaml --only pythia-160m --purge-cache \
    --out-dir /opt/ml/checkpoints/outputs/e1

# E2 data: tokenize once (CPU-heavy; a CPU instance is fine)
$L --run data --instance ml.c6i.8xlarge -- python -m kvrho.train.data_prep \
    --out /opt/ml/checkpoints/fineweb_edu_gpt2 --num-proc 30

# E2 training: shards mounted as an input channel
$L --run e2-125m-qk_norm-lr6e-4-s0 --input tokens=s3://<bucket>/kv-rho-census/runs/data/fineweb_edu_gpt2/ \
    --max-hours 24 -- python -m kvrho.train.train --config configs/e2_125m.yaml --arm qk_norm \
    --data-dir /opt/ml/input/data/tokens --out-root /opt/ml/checkpoints/e2

# Results back to the laptop
uv run --extra aws python scripts/aws/pull.py --run e1 --dest outputs/aws/e1 --include .parquet
```

Credentials such as `HF_TOKEN` and AWS keys go in environment variables or a gitignored `.env`, never in the repo.

## Layout

```
src/kvrho/
  capture/      custom attention function: passthrough / capture / patch (one KV head -> compressor)
  stats/        raw & centered rho, Gamma, logit spread, tail mass (batched over heads)
  data/         held-out FineWeb-Edu evaluation text
  census.py     E1: per-head stats for one (model, revision)
  e3.py         E3: per-head delta-KL + predictor stats for one (model, sequence)
  compressors/  interface (attend_lse + merge) and bit accounting; Exact, QJL, TurboQuant (optional key
                centering), H2O + sinks, TopKOracle, UniformSubset, KernelHalving (coreset)
  eval/         per-head delta-KL: reference + fast (cached context, continuation-only passes)
  train/        E2: model (3 arms), FineWeb-Edu shard prep, resumable trainer
  storage/      checkpoint selection, Hub weight audit, cache purging
  analysis.py   loading and aggregating results; threshold rules, held-out and bootstrap evaluation, profiles
tests/          synthetic tests, run on CPU
configs/        experiment configs
scripts/        entry points: run_e1.py, run_e3.py, e3_context_stats.py, e3_additivity.py, run_e2_census.py,
                analysis (e3_robustness.py, e3_failure_heads.py, make_figures.py), aws/ (launch, pull)
notebooks/      E1 / progress-report figures only, no logic
reports/figures/final/  figures for the final report (make_figures.py)
```

## Conventions

- One KV head at a time: `K, V: [n, d]`, and `Q: [L, d]` with the softmax scale folded in. For GQA, stack the queries of every query head in the group along `L`.
- All costs go through `Compressor.bits()`. Every method is charged for keys, values, and per-token metadata.
- Large artifacts (data, checkpoints, captures, parquet results) live in S3, not git.
