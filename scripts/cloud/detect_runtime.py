#!/usr/bin/env python3
"""
VISTA-VLM V8.1 Cloud Runtime Detector.
Inspects real GPU, CUDA, driver, PyTorch, precision (BF16/FP16/TF32), RAM, CPU,
disk capacity, and runtime type (Colab G4 / Kaggle / local RTX 2050 / CPU).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from vista_vlm.cloud.runtime import (
    detect_runtime_environment,
    format_zero_cost_check,
    select_training_profile,
    write_json_atomic,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Detect compute runtime and recommended V8.1 training profile.")
    parser.add_argument("--effective-batch-size", type=int, default=8)
    parser.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--output", default=None, help="Optional JSON output path.")
    parser.add_argument("--est-minutes", type=int, default=30)
    parser.add_argument("--est-storage-gb", type=float, default=2.0)
    args = parser.parse_args()

    env = detect_runtime_environment()
    profile = select_training_profile(
        env,
        effective_batch_size=args.effective_batch_size,
        requested_precision=args.precision,
    )
    zero_cost = format_zero_cost_check(env, est_minutes=args.est_minutes, est_storage_gb=args.est_storage_gb)

    report = {
        "environment": env,
        "recommended_profile": profile,
        "zero_cost_check": zero_cost,
    }
    if args.output:
        write_json_atomic(args.output, report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
