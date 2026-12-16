"""Launch a command as a SageMaker training job. Dry run by default: prints the request, creates nothing.

    uv run --extra aws python scripts/aws/launch.py --run e1 -- \\
        python scripts/run_e1.py --config configs/e1.yaml --only pythia-160m --purge-cache \\
        --out-dir /opt/ml/checkpoints/outputs/e1
    # ...check the printed request, then add --submit to actually create the job.

Code: `git archive HEAD` (committed code only, so every job is reproducible from its commit) plus
sm_entry.py at the tarball root, uploaded to s3://<bucket>/<prefix>/code/<commit>.tar.gz.
Outputs: /opt/ml/checkpoints <-> s3://<bucket>/<prefix>/runs/<run>/ (synced during the job and restored at the
start of later jobs with the same --run, so resumable scripts pick up where they stopped).
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def code_tarball() -> tuple[bytes, str]:
    """git archive of HEAD, with scripts/aws/sm_entry.py also placed at the root as sm_entry.py."""
    commit = git("rev-parse", "--short=12", "HEAD")
    archive = subprocess.run(
        ["git", "archive", "--format=tar", "HEAD"], cwd=ROOT, check=True, capture_output=True
    ).stdout
    buf = io.BytesIO()
    with tarfile.open(fileobj=io.BytesIO(archive)) as src, tarfile.open(fileobj=buf, mode="w:gz") as dst:
        for member in src.getmembers():
            dst.addfile(member, src.extractfile(member) if member.isfile() else None)
        entry = (ROOT / "scripts/aws/sm_entry.py").read_bytes()
        info = tarfile.TarInfo("sm_entry.py")
        info.size, info.mode, info.mtime = len(entry), 0o644, int(time.time())
        dst.addfile(info, io.BytesIO(entry))
    return buf.getvalue(), commit


def build_request(
    cfg: dict, run: str, job_name: str, code_uri: str, cmd: list[str], spot: bool, inputs: dict[str, str]
) -> dict:
    base = f"s3://{cfg['bucket']}/{cfg['prefix']}"
    max_s = int(cfg["max_hours"] * 3600)
    req = {
        "TrainingJobName": job_name,
        "AlgorithmSpecification": {"TrainingImage": cfg["image"], "TrainingInputMode": "File"},
        "RoleArn": cfg["role_arn"],
        # SageMaker's script-mode convention: values are JSON-encoded strings.
        "HyperParameters": {
            "sagemaker_program": json.dumps("sm_entry.py"),
            "sagemaker_submit_directory": json.dumps(code_uri),
            "cmd": json.dumps(json.dumps(cmd)),
        },
        "OutputDataConfig": {"S3OutputPath": f"{base}/sm-output/"},
        "ResourceConfig": {
            "InstanceType": cfg["instance"],
            "InstanceCount": 1,
            "VolumeSizeInGB": cfg["volume_gb"],
        },
        "StoppingCondition": {"MaxRuntimeInSeconds": max_s},
        "CheckpointConfig": {"S3Uri": f"{base}/runs/{run}/", "LocalPath": "/opt/ml/checkpoints"},
        "Tags": [{"Key": k, "Value": str(v)} for k, v in {**cfg.get("tags", {}), "run": run}.items()],
    }
    if spot:
        req["EnableManagedSpotTraining"] = True
        req["StoppingCondition"]["MaxWaitTimeInSeconds"] = 2 * max_s
    if inputs:
        req["InputDataConfig"] = [
            {
                "ChannelName": name,
                "InputMode": "File",
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": uri,
                        "S3DataDistributionType": "FullyReplicated",
                    }
                },
            }
            for name, uri in inputs.items()
        ]
    return req


def main() -> None:
    ap = argparse.ArgumentParser(usage="launch.py [options] -- <command ...>")
    ap.add_argument("--config", default="configs/aws.yaml")
    ap.add_argument("--run", required=True, help="output namespace, e.g. e1 or e2-125m-qk_norm-lr6e-4-s0")
    ap.add_argument("--instance", default=None)
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--spot", action="store_true", help="managed spot (needs spot quota for the instance)")
    ap.add_argument(
        "--input",
        action="append",
        default=[],
        metavar="NAME=S3URI",
        help="data channel, mounted at /opt/ml/input/data/NAME",
    )
    ap.add_argument("--allow-dirty", action="store_true", help="launch even with uncommitted changes")
    ap.add_argument("--submit", action="store_true", help="actually upload code and create the job")
    argv = sys.argv[1:]
    if "--" not in argv:
        ap.error("put the command after --")
    split = argv.index("--")
    args, cmd = ap.parse_args(argv[:split]), argv[split + 1 :]

    cfg = yaml.safe_load((ROOT / args.config).read_text())
    cfg["instance"] = args.instance or cfg["instance"]
    cfg["max_hours"] = args.max_hours or cfg["max_hours"]
    missing = [k for k in ("bucket", "role_arn") if not cfg.get(k)]
    if missing and args.submit:
        sys.exit(f"set {missing} in {args.config} first (see README, AWS setup)")
    if git("status", "--porcelain", "--untracked-files=no") and not args.allow_dirty:
        sys.exit("uncommitted changes: commit first (jobs run the committed HEAD) or pass --allow-dirty")

    tarball, commit = code_tarball()
    code_uri = f"s3://{cfg['bucket']}/{cfg['prefix']}/code/{commit}.tar.gz"
    job_name = f"kvrho-{args.run}-{time.strftime('%m%d-%H%M%S')}".replace("_", "-").replace(".", "p")[:63]
    inputs = dict(s.split("=", 1) for s in args.input)
    req = build_request(cfg, args.run, job_name, code_uri, cmd, args.spot, inputs)

    print(json.dumps(req, indent=2))
    print(f"\ncode: {len(tarball) / 1e6:.2f} MB at commit {commit}")
    if not args.submit:
        print("dry run: nothing uploaded or created. Re-run with --submit to launch.")
        return

    import boto3

    session = boto3.Session(profile_name=cfg["profile"], region_name=cfg["region"])
    bucket_key = code_uri.removeprefix(f"s3://{cfg['bucket']}/")
    session.client("s3").put_object(Bucket=cfg["bucket"], Key=bucket_key, Body=tarball)
    session.client("sagemaker").create_training_job(**req)
    print(f"created {job_name}")
    print(
        f"logs:   aws logs tail /aws/sagemaker/TrainingJobs --log-stream-name-prefix {job_name} --follow "
        f"--profile {cfg['profile']}"
    )
    print(
        f"status: aws sagemaker describe-training-job --training-job-name {job_name} "
        f"--query TrainingJobStatus --profile {cfg['profile']}"
    )


if __name__ == "__main__":
    main()
