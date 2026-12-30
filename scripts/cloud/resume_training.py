#!/usr/bin/env python3
"""
VISTA-VLM V8.1 Interrupted-Session Resume Script.
Locates `last.ckpt` in an output directory, verifies integrity, and resumes
training cleanly via `scripts/cloud/train_v8_1.py`.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from vista_vlm.cloud.runtime import verify_artifact_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Resume an interrupted V8.1 training session.")
    parser.add_argument("--run-dir", required=True, help="Directory containing last.ckpt and artifact_manifest.json.")
    parser.add_argument("--config", default="configs/training_v8_1.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--offline-only", action="store_true")
    parser.add_argument("--skip-manifest-check", action="store_true")
    args, extra = parser.parse_known_args()

    last_ckpt = os.path.join(args.run_dir, "last.ckpt")
    if not os.path.isfile(last_ckpt):
        raise FileNotFoundError(f"No resumable checkpoint found at: {last_ckpt}")

    manifest = os.path.join(args.run_dir, "artifact_manifest.json")
    if os.path.isfile(manifest) and not args.skip_manifest_check:
        ok, errs = verify_artifact_manifest(manifest)
        if not ok:
            print(f"[WARN] Manifest check flagged issues (expected if killed mid-write): {errs}")

    cmd = [
        sys.executable,
        os.path.join(os.path.dirname(__file__), "train_v8_1.py"),
        "--config", args.config,
        "--output-dir", args.run_dir,
        "--resume", last_ckpt,
    ]
    if args.epochs is not None:
        cmd.extend(["--epochs", str(args.epochs)])
    if args.offline_only:
        cmd.append("--offline-only")
    cmd.extend(extra)

    print("Launching resume command:", " ".join(cmd))
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
