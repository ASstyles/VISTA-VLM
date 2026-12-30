#!/usr/bin/env python3
"""
VISTA-VLM V8.1 Cloud Training Preparation Script.
Validates shared YAML config, verifies dataset mount & split disjointness,
checks pretrained backbone cache, and writes a resolved run plan without
silently altering hyperparameters across hardware platforms.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from vista_vlm.cloud.runtime import (
    compute_dict_digest,
    detect_runtime_environment,
    format_zero_cost_check,
    select_training_profile,
    write_json_atomic,
)
from vista_vlm.data.splits import SplitGuard, validate_no_partition_leakage
from vista_vlm.data.visa import VisADataset
from vista_vlm.utils.provenance import compute_file_sha256


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate config, dataset, and hardware before V8.1 training.")
    parser.add_argument("--config", default="configs/training_v8_1.yaml")
    parser.add_argument("--data-root", default=None, help="Override data.root_dir from config.")
    parser.add_argument("--output-dir", default="checkpoints/v8_1/prepared")
    parser.add_argument("--manifest-path", default="data/manifests/real/visa_v8_0_split_manifest.json")
    parser.add_argument("--verify-content-hash", action="store_true")
    parser.add_argument("--skip-backbone-check", action="store_true")
    args = parser.parse_args()

    if not os.path.isfile(args.config):
        raise FileNotFoundError(f"Training config not found: {args.config}")
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_root = args.data_root or cfg["data"]["root_dir"]
    cats = cfg["data"]["categories"]
    seed = int(cfg["optimization"]["seeds"][0])
    proto = cfg["data"].get("split_protocol", "5partition")
    image_size = int(cfg["model"]["image_size"])

    env = detect_runtime_environment(check_path=data_root if os.path.exists(data_root) else ".")
    profile = select_training_profile(
        env,
        effective_batch_size=int(cfg["optimization"]["effective_batch_size"]),
        requested_precision=cfg["precision"].get("mode", "auto"),
    )

    dataset_summary = {"available": False, "data_root": data_root, "categories_checked": []}
    if os.path.isdir(data_root):
        guard = SplitGuard(experiment_id="v8_1_prepare_check")
        counts = {}
        for cat in cats:
            cat_dir = os.path.join(data_root, cat)
            if not os.path.isdir(cat_dir):
                continue
            part_map = {}
            cat_counts = {}
            for sp in ("train", "val_select", "val_calibration", "val_tuning", "test"):
                ds = VisADataset(data_root, category=cat, split=sp, protocol=proto, seed=seed, image_size=image_size)
                part_map[sp] = ds.samples
                cat_counts[sp] = len(ds.samples)
                guard.register_partition(f"{cat}/{sp}", [s.image_id for s in ds.samples])
            validate_no_partition_leakage(part_map, check_content_hash=args.verify_content_hash)
            counts[cat] = cat_counts
            dataset_summary["categories_checked"].append(cat)
        guard.assert_all_disjoint()
        dataset_summary["available"] = len(counts) > 0
        dataset_summary["partition_counts"] = counts
        dataset_summary["leakage_check_passed"] = True
        dataset_summary["manifest_path"] = args.manifest_path
        dataset_summary["manifest_sha256"] = compute_file_sha256(args.manifest_path)

    backbone_status = {"checked": False}
    if not args.skip_backbone_check:
        try:
            from vista_vlm.models.backbones.dinov2 import dinov2_vits14
            bb = dinov2_vits14(img_size=image_size, pretrained=True, offline_only=False)
            backbone_status = {"checked": True, "ok": True, **bb.get_provenance()}
        except Exception as exc:
            backbone_status = {"checked": True, "ok": False, "error": str(exc)}

    plan = {
        "schema_version": "8.1.0",
        "config_path": args.config,
        "config_sha256": compute_file_sha256(args.config),
        "resolved_config_digest": compute_dict_digest(cfg),
        "environment": env,
        "training_profile": profile,
        "zero_cost_check": format_zero_cost_check(env, est_minutes=int(cfg["zero_cost_policy"]["max_session_minutes"])),
        "dataset_summary": dataset_summary,
        "backbone_status": backbone_status,
        "hyperparameters_unchanged": True,
    }
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "training_plan.json")
    write_json_atomic(out_path, plan)
    print(f"Prepared V8.1 training plan: {out_path}")
    print(json.dumps({
        "runtime_type": env["runtime_type"],
        "tier": profile["tier"],
        "amp_dtype": profile["amp_dtype"],
        "dataset_available": dataset_summary["available"],
        "categories_ready": len(dataset_summary["categories_checked"]),
        "backbone_ok": backbone_status.get("ok"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
