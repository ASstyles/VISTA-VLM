#!/usr/bin/env python3
"""
VISTA-VLM V8.1 Cloud Environment Report Generator.
Saves a comprehensive machine-readable environment.json for cloud/local training runs.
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
    parser = argparse.ArgumentParser(description="Emit machine-readable environment.json report.")
    parser.add_argument("--output", default="experiments/v8_1/environment.json")
    parser.add_argument("--effective-batch-size", type=int, default=8)
    parser.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--check-path", default=".")
    args = parser.parse_args()

    env = detect_runtime_environment(check_path=args.check_path)
    profile = select_training_profile(
        env,
        effective_batch_size=args.effective_batch_size,
        requested_precision=args.precision,
    )
    sw = {}
    for pkg in ("numpy", "scipy", "sklearn", "cv2", "PIL", "transformers", "huggingface_hub", "safetensors", "psutil", "yaml"):
        try:
            mod = __import__(pkg)
            sw[pkg] = str(getattr(mod, "__version__", "installed"))
        except Exception:
            sw[pkg] = "missing"

    payload = {
        "schema_version": "8.1.0",
        "environment": env,
        "training_profile": profile,
        "zero_cost_check": format_zero_cost_check(env),
        "software_versions": sw,
    }
    sha = write_json_atomic(args.output, payload)
    print(f"Saved environment report: {args.output} (sha256={sha[:12]}...)")
    print(json.dumps({"runtime_type": env["runtime_type"], "gpu_count": env["gpu_count"], "profile_tier": profile["tier"], "amp_dtype": profile["amp_dtype"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
