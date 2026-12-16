"""Entry point inside a SageMaker training job (copied to the root of the code tarball by launch.py).

SageMaker extracts the code to /opt/ml/code and runs `python sm_entry.py --cmd '<json list>'`.
We build the locked environment with uv (Python 3.12, pinned torch/transformers), independent of the
container's own Python, then run the command. Anything written under /opt/ml/checkpoints is synced to
S3 continuously by SageMaker (CheckpointConfig) and restored at the start of the next job with the same run.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys


def sh(args: list[str], **kw) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run(args, check=True, **kw)


def job_env(base) -> dict:
    """Environment for uv and the job command.

    The AWS image sets PYTHONPATH to its own Python 3.13 stdlib; our locked environment is Python 3.12, which
    would import 3.13's typing.py through it and crash, so PYTHONPATH/PYTHONHOME are dropped.
    """
    env = {k: v for k, v in base.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env.update({"UV_LINK_MODE": "copy", "PYTHONUNBUFFERED": "1"})
    # Large caches go on the ML storage volume (mounted at /opt/ml), outside the S3-synced checkpoints dir.
    env.setdefault("HF_HOME", "/opt/ml/hf_home")
    env.setdefault("UV_CACHE_DIR", "/opt/ml/uv_cache")
    return env


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmd", required=True, help='JSON list, e.g. ["python", "scripts/run_e1.py", ...]')
    args, _ = ap.parse_known_args()
    cmd = json.loads(args.cmd)

    os.chdir(os.path.dirname(os.path.abspath(__file__)))  # the extracted code directory
    env = job_env(os.environ)

    sh([sys.executable, "-m", "pip", "install", "--quiet", "uv"], env=env)
    sh(["uv", "sync", "--frozen", "--no-dev"], env=env)
    if shutil.which("nvidia-smi"):  # absent on CPU instances (e.g. the data-prep job)
        subprocess.run(["nvidia-smi"], check=False)
    result = subprocess.run(["uv", "run", "--frozen", "--no-dev", *cmd], env=env, check=False)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
