#!/usr/bin/env python3
"""VISTA-VLM V8.2 Resumable Cloud Session Wrapper."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="Resume an interrupted V8.2 training session from last.ckpt.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--config", default="configs/training_v8_2.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--offline-only", action="store_true")
    args = parser.parse_args()

    ckpt = os.path.join(args.run_dir, "last.ckpt")
    if not os.path.isfile(ckpt):
        print(f"ERROR: No resumable checkpoint found at {ckpt}", file=sys.stderr)
        return 1

    cmd = [
        sys.executable,
        os.path.join(os.path.dirname(__file__), "run_v8_2_training.py"),
        "--config", args.config,
        "--output-dir", args.run_dir,
        "--resume", ckpt,
    ]
    if args.epochs is not None:
        cmd += ["--epochs", str(args.epochs)]
    if args.offline_only:
        cmd.append("--offline-only")
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
