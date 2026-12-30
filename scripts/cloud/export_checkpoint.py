#!/usr/bin/env python3
"""
VISTA-VLM V8.1 Checkpoint Exporter.
Extracts a lightweight inference-only checkpoint (dropping optimizer/scheduler/RNG
states) from a full resumable `.ckpt` and emits SHA-256 export metadata.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from vista_vlm.cloud.runtime import write_json_atomic
from vista_vlm.utils.provenance import compute_file_sha256


def main() -> int:
    parser = argparse.ArgumentParser(description="Export lightweight inference checkpoint from full training .ckpt.")
    parser.add_argument("--input", required=True, help="Source full checkpoint (.ckpt).")
    parser.add_argument("--output", required=True, help="Destination inference checkpoint (.pth).")
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        raise FileNotFoundError(f"Input checkpoint not found: {args.input}")

    payload = torch.load(args.input, map_location="cpu", weights_only=False)
    exported = {
        "schema_version": payload.get("schema_version", "8.1.0"),
        "track_id": payload.get("track_id", "VISTA-Full"),
        "model_state_dict": payload["model_state_dict"],
        "memory_bank_state": payload.get("memory_bank_state"),
        "epoch": payload.get("epoch"),
        "global_step": payload.get("global_step"),
        "seed": payload.get("seed"),
        "training_config": payload.get("training_config"),
        "dataset_manifest_sha256": payload.get("dataset_manifest_sha256"),
        "source_commit": payload.get("source_commit"),
        "backbone_model_id": payload.get("backbone_model_id"),
        "backbone_revision": payload.get("backbone_revision"),
        "backbone_checkpoint_sha256": payload.get("backbone_checkpoint_sha256"),
        "backbone_weights_status": payload.get("backbone_weights_status"),
        "trainable_parameter_count": payload.get("trainable_parameter_count"),
        "total_parameter_count": payload.get("total_parameter_count"),
        "best_val_metrics": payload.get("best_val_metrics"),
        "exported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_checkpoint_sha256": compute_file_sha256(args.input),
    }

    parent = os.path.dirname(args.output)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = f"{args.output}.tmp"
    torch.save(exported, tmp)
    os.replace(tmp, args.output)

    out_sha = compute_file_sha256(args.output)
    meta_path = f"{args.output}.meta.json"
    meta = {
        "exported_path": args.output,
        "exported_sha256": out_sha,
        "exported_size_bytes": os.path.getsize(args.output),
        "source_path": args.input,
        "source_sha256": exported["source_checkpoint_sha256"],
        "source_size_bytes": os.path.getsize(args.input),
        "track_id": exported["track_id"],
        "epoch": exported["epoch"],
        "best_val_metrics": exported["best_val_metrics"],
        "backbone_weights_status": exported["backbone_weights_status"],
        "source_commit": exported["source_commit"],
    }
    write_json_atomic(meta_path, meta)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
