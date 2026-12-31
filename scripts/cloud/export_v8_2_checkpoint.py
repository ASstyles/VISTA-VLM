#!/usr/bin/env python3
"""VISTA-VLM V8.2 Inference-Only Checkpoint Exporter & SHA-256 Signer."""
from __future__ import annotations

import argparse
import os
import sys
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from vista_vlm.cloud.runtime import write_json_atomic
from vista_vlm.utils.provenance import compute_file_sha256


def main() -> int:
    parser = argparse.ArgumentParser(description="Strip optimizer/scheduler/RNG state for compact inference export.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    payload = torch.load(args.input, map_location="cpu", weights_only=False)
    slim = {
        "schema_version": "8.2.0",
        "export_type": "inference_only",
        "track_id": payload.get("track_id", "VISTA-Full"),
        "model_state_dict": payload["model_state_dict"],
        "memory_bank_state": payload.get("memory_bank_state"),
        "training_config": payload.get("training_config", {}),
        "source_commit": payload.get("source_commit", "unknown"),
        "backbone_model_id": payload.get("backbone_model_id", "unknown"),
        "backbone_revision": payload.get("backbone_revision", "unknown"),
        "backbone_checkpoint_sha256": payload.get("backbone_checkpoint_sha256", "unknown"),
        "best_val_metrics": payload.get("best_val_metrics", {}),
        "epoch": payload.get("epoch", 0),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    tmp = f"{args.output}.tmp"
    torch.save(slim, tmp)
    os.replace(tmp, args.output)
    sha = compute_file_sha256(args.output)
    meta = {
        "schema_version": "8.2.0",
        "source_checkpoint": args.input,
        "source_sha256": compute_file_sha256(args.input),
        "exported_path": args.output,
        "exported_sha256": sha,
        "exported_bytes": os.path.getsize(args.output),
    }
    write_json_atomic(f"{args.output}.manifest.json", meta)
    print(f"Exported compact checkpoint: {args.output} ({meta['exported_bytes']} bytes, sha256={sha[:12]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
