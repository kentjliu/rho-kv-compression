"""SageMaker launcher: request shape, code tarball, and the hyperparameter round trip into sm_entry."""

import importlib.util
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_script(rel: str):
    spec = importlib.util.spec_from_file_location(Path(rel).stem, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CFG = {
    "bucket": "b",
    "prefix": "p",
    "role_arn": "arn:aws:iam::1:role/r",
    "image": "img",
    "instance": "ml.g6e.xlarge",
    "volume_gb": 100,
    "max_hours": 2,
    "tags": {"project": "coms6998"},
}


def test_request_shape_and_cmd_round_trip():
    launch = load_script("scripts/aws/launch.py")
    cmd = ["python", "scripts/run_e1.py", "--config", "configs/e1.yaml", "--only", "pythia-160m"]
    req = launch.build_request(
        CFG,
        "e1",
        "kvrho-e1-x",
        "s3://b/p/code/abc.tar.gz",
        cmd,
        spot=True,
        inputs={"tokens": "s3://b/p/runs/data/"},
    )

    assert req["CheckpointConfig"] == {"S3Uri": "s3://b/p/runs/e1/", "LocalPath": "/opt/ml/checkpoints"}
    assert req["StoppingCondition"] == {"MaxRuntimeInSeconds": 7200, "MaxWaitTimeInSeconds": 14400}
    assert req["InputDataConfig"][0]["ChannelName"] == "tokens"
    assert {"Key": "run", "Value": "e1"} in req["Tags"]

    # The SageMaker toolkit JSON-decodes each hyperparameter, then passes it as --cmd <value>.
    hp = {k: json.loads(v) for k, v in req["HyperParameters"].items()}
    assert hp["sagemaker_program"] == "sm_entry.py"
    assert json.loads(hp["cmd"]) == cmd


def test_code_tarball_has_entry_at_root():
    launch = load_script("scripts/aws/launch.py")
    data, commit = launch.code_tarball()
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        names = tar.getnames()
    assert "sm_entry.py" in names and "pyproject.toml" in names and "uv.lock" in names
    assert len(commit) == 12


def test_job_env_drops_container_pythonpath():
    entry = load_script("scripts/aws/sm_entry.py")
    env = entry.job_env(
        {"PYTHONPATH": "/usr/local/lib/python3.13", "PYTHONHOME": "/x", "PATH": "/bin", "HF_HOME": "/h"}
    )
    assert "PYTHONPATH" not in env and "PYTHONHOME" not in env
    assert env["PATH"] == "/bin" and env["HF_HOME"] == "/h" and env["UV_CACHE_DIR"] == "/opt/ml/uv_cache"


def test_entry_runs_without_nvidia_smi(monkeypatch):
    """CPU instances have no nvidia-smi; the entry point must not crash before running the command."""
    import subprocess

    entry = load_script("scripts/aws/sm_entry.py")
    calls = []
    monkeypatch.setattr(entry.shutil, "which", lambda name: None)
    monkeypatch.setattr(
        entry.subprocess, "run", lambda args, **kw: calls.append(args) or subprocess.CompletedProcess(args, 0)
    )
    monkeypatch.setattr(entry.os, "chdir", lambda path: None)
    monkeypatch.setattr("sys.argv", ["sm_entry.py", "--cmd", '["python", "-c", "pass"]'])
    try:
        entry.main()
    except SystemExit as e:
        assert e.code == 0
    assert ["nvidia-smi"] not in calls and calls[-1][-3:] == ["python", "-c", "pass"]
