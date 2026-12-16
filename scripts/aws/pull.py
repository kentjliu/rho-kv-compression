"""Download a run's outputs from S3 (s3://<bucket>/<prefix>/runs/<run>/) into a local directory.

    uv run --extra aws python scripts/aws/pull.py --run e1 --dest outputs/aws/e1 --include .parquet

Only files that are missing locally or differ in size are downloaded.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import boto3
import yaml

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/aws.yaml")
    ap.add_argument("--run", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--include", default="", help="only keys containing this substring (e.g. .parquet)")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text())
    s3 = boto3.Session(profile_name=cfg["profile"], region_name=cfg["region"]).client("s3")
    prefix = f"{cfg['prefix']}/runs/{args.run}/"
    n = 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=cfg["bucket"], Prefix=prefix):
        for obj in page.get("Contents", []):
            if args.include not in obj["Key"]:
                continue
            local = Path(args.dest) / obj["Key"].removeprefix(prefix)
            if local.exists() and local.stat().st_size == obj["Size"]:
                continue
            local.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(cfg["bucket"], obj["Key"], str(local))
            n += 1
    print(f"downloaded {n} files to {args.dest}")


if __name__ == "__main__":
    main()
