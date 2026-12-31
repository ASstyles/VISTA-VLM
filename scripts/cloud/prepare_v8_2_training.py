#!/usr/bin/env python3
"""VISTA-VLM V8.2 Training Preparation & Canonical Benchmark Manifest Builder."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from vista_vlm.cloud.runtime import write_json_atomic
from vista_vlm.data.splits import V7_4_EXPOSED_FULL_VISA_CATEGORIES
from vista_vlm.data.visa import VISA_CATEGORIES
from vista_vlm.utils.provenance import compute_file_sha256, get_git_commit, is_git_dirty


def build_canonical_benchmark(
    source_manifest_path: str,
    output_manifest_path: str,
    *,
    max_test_per_class: int = 12,
    max_tune_per_class: int = 8,
    max_val_per_class: int = 8,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Locks ONE canonical shared benchmark manifest so EVERY model track
    (VISTA-Memory, VISTA-Full, PatchCore, PaDiM, VISTA-Edge) is evaluated
    on the EXACT same sample IDs and ground-truth masks!
    """
    with open(source_manifest_path, "r", encoding="utf-8") as f:
        src = json.load(f)

    grouped: Dict[str, Dict[str, Dict[str, List[Dict[str, Any]]]]] = defaultdict(
        lambda: defaultdict(lambda: {"norm": [], "anom": []})
    )
    for s in src["samples"]:
        cls_key = "anom" if s.get("is_anomaly") else "norm"
        grouped[s["category"]][s["split"]][cls_key].append(s)

    selected: List[Dict[str, Any]] = []
    counts_by_split: Dict[str, int] = defaultdict(int)
    counts_by_cat: Dict[str, Dict[str, int]] = {}
    id_set = set()

    for cat in sorted(VISA_CATEGORIES):
        c_counts: Dict[str, int] = {}
        # Keep deterministic sorted order by sample ID before balanced selection
        for split, cap in (
            ("val_select", max_val_per_class),
            ("val_tuning", max_tune_per_class),
            ("test", max_test_per_class),
        ):
            norms = sorted(grouped[cat][split]["norm"], key=lambda r: r["sample_id"])
            anoms = sorted(grouped[cat][split]["anom"], key=lambda r: r["sample_id"])
            chosen_n = norms[:cap] if cap > 0 else norms
            chosen_a = anoms[:cap] if cap > 0 else anoms
            for item in chosen_n + chosen_a:
                sid = item["sample_id"]
                if sid in id_set:
                    raise RuntimeError(f"Duplicate sample_id detected: {sid}")
                id_set.add(sid)
                selected.append(item)
                counts_by_split[split] += 1
            c_counts[split] = len(chosen_n) + len(chosen_a)
            c_counts[f"{split}_norm"] = len(chosen_n)
            c_counts[f"{split}_anom"] = len(chosen_a)
        # Keep full normal calibration count metadata reference
        c_counts["available_train_norm"] = len(grouped[cat]["train"]["norm"])
        c_counts["available_val_cal_norm"] = len(grouped[cat]["val_calibration"]["norm"])
        counts_by_cat[cat] = c_counts

    # Deterministic SHA-256 over locked test sample IDs
    test_ids = sorted(s["sample_id"] for s in selected if s["split"] == "test")
    test_ids_sha = hashlib.sha256("\n".join(test_ids).encode("utf-8")).hexdigest()

    canonical = {
        "schema_version": "8.2.0",
        "name": "VisA-12Cat Canonical Shared Benchmark (V8.2)",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_commit": get_git_commit(),
        "git_dirty": is_git_dirty(),
        "source_manifest_path": source_manifest_path.replace("\\", "/"),
        "source_manifest_sha256": compute_file_sha256(source_manifest_path),
        "license": "CC BY 4.0 (VisA official LICENSE-DATASET verified)",
        "exposure_status": "HISTORICALLY_EXPOSED_NOT_BLIND",
        "exposed_categories": list(V7_4_EXPOSED_FULL_VISA_CATEGORIES),
        "seed": seed,
        "caps_per_class": {
            "val_select": max_val_per_class,
            "val_tuning": max_tune_per_class,
            "test": max_test_per_class,
        },
        "counts_by_split": dict(counts_by_split),
        "counts_by_category": counts_by_cat,
        "test_sample_count": len(test_ids),
        "test_sample_ids_sha256": test_ids_sha,
        "test_sample_ids": test_ids,
        "samples": selected,
    }
    write_json_atomic(output_manifest_path, canonical)
    return canonical


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare V8.2 canonical shared benchmark manifest and verify data.")
    parser.add_argument("--source-manifest", default="data/manifests/real/visa_v8_0_split_manifest.json")
    parser.add_argument("--output-manifest", default="data/manifests/real/visa_v8_2_canonical_benchmark.json")
    parser.add_argument("--max-test-per-class", type=int, default=20, help="0 = all available test samples.")
    parser.add_argument("--max-tune-per-class", type=int, default=12)
    parser.add_argument("--max-val-per-class", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not os.path.isfile(args.source_manifest):
        print(f"ERROR: source manifest missing: {args.source_manifest}", file=sys.stderr)
        return 1

    canonical = build_canonical_benchmark(
        args.source_manifest,
        args.output_manifest,
        max_test_per_class=args.max_test_per_class,
        max_tune_per_class=args.max_tune_per_class,
        max_val_per_class=args.max_val_per_class,
        seed=args.seed,
    )
    print(
        f"Canonical V8.2 manifest written: {args.output_manifest} | "
        f"counts={canonical['counts_by_split']} | "
        f"test_ids_sha256={canonical['test_sample_ids_sha256'][:12]}..."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
