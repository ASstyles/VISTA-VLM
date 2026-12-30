#!/usr/bin/env python3
"""
VISTA-VLM V8.1 Checkpoint Integrity & Schema Validator.
Checks that a local or cloud-downloaded checkpoint is structurally intact,
contains required provenance metadata, and has finite weights.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from vista_vlm.utils.provenance import compute_file_sha256

REQUIRED_KEYS = [
    "model_state_dict",
    "track_id",
    "epoch",
    "source_commit",
    "backbone_model_id",
    "backbone_weights_status",
]


def validate_checkpoint_file(path: str, *, require_optimizer: bool = False, check_finite: bool = True) -> dict:
    errors = []
    if not os.path.isfile(path):
        return {"valid": False, "path": path, "errors": [f"FILE_NOT_FOUND: {path}"]}

    sha = compute_file_sha256(path)
    sz = os.path.getsize(path)
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        return {"valid": False, "path": path, "sha256": sha, "errors": [f"DESERIALIZATION_ERROR: {exc}"]}

    if not isinstance(payload, dict):
        return {"valid": False, "path": path, "sha256": sha, "errors": ["INVALID_FORMAT: expected dict payload"]}

    for k in REQUIRED_KEYS:
        if k not in payload or payload[k] is None:
            errors.append(f"MISSING_KEY: {k}")

    if require_optimizer and payload.get("optimizer_state_dict") is None:
        errors.append("MISSING_OPTIMIZER_STATE")

    sd = payload.get("model_state_dict") or {}
    non_finite = []
    if check_finite and isinstance(sd, dict):
        for k, v in sd.items():
            if isinstance(v, torch.Tensor) and v.is_floating_point() and not torch.isfinite(v).all():
                non_finite.append(k)
    if non_finite:
        errors.append(f"NON_FINITE_WEIGHTS: {non_finite[:5]} (total={len(non_finite)})")

    return {
        "valid": len(errors) == 0,
        "path": path,
        "size_bytes": sz,
        "sha256": sha,
        "track_id": payload.get("track_id"),
        "epoch": payload.get("epoch"),
        "global_step": payload.get("global_step"),
        "trainable_parameter_count": payload.get("trainable_parameter_count"),
        "source_commit": payload.get("source_commit"),
        "backbone_weights_status": payload.get("backbone_weights_status"),
        "has_memory_bank": payload.get("memory_bank_state") is not None,
        "has_optimizer": payload.get("optimizer_state_dict") is not None,
        "tensor_count": len(sd) if isinstance(sd, dict) else 0,
        "best_val_metrics": payload.get("best_val_metrics"),
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a V8.1 checkpoint file.")
    parser.add_argument("checkpoint", help="Path to .ckpt or .pth file.")
    parser.add_argument("--require-optimizer", action="store_true")
    parser.add_argument("--skip-finite-check", action="store_true")
    args = parser.parse_args()

    res = validate_checkpoint_file(args.checkpoint, require_optimizer=args.require_optimizer, check_finite=not args.skip_finite_check)
    print(json.dumps(res, indent=2))
    return 0 if res["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
