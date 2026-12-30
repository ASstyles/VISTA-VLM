"""
VISTA-VLM V8.0 Leakage-Free Split Protocol & Overlap Validator.
===============================================================
Enforces strict scientific isolation across up to 6 disjoint partitions:
  1. `train`           — Normal reference images (memory bank / model training)
  2. `val_select`      — Architecture, layer, smoothing, prompt & hyperparameter selection
  3. `val_calibration` — Normal-only split-conformal calibration
  4. `val_tuning`      — Pixel/image threshold & selective-policy tuning
  5. `val_risk_audit`  — Independent selective-risk audit (Clopper-Pearson bounds)
  6. `test`            — Untouched final blind evaluation partition

Guarantees:
  - Deterministic seeded stratified assignment (no filename-order bias).
  - Stable sample IDs and SHA-256 content hashes for every sample.
  - Zero cross-partition overlap on sample IDs, canonical paths, or SHA-256 image digests.
  - Explicit `SplitGuard` preventing test-partition access during model selection,
    hyperparameter tuning, prompt selection, calibration, or threshold tuning.
  - Explicit exposure history tracking for previously examined V7.4 categories.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from vista_vlm.data.common_schema import ImageSample

VALID_PARTITIONS: Tuple[str, ...] = (
    "train",
    "val_select",
    "val_calibration",
    "val_tuning",
    "val_risk_audit",
    "test",
)

SELECTION_PURPOSES: Set[str] = {
    "architecture_selection",
    "hyperparameter_selection",
    "layer_selection",
    "coreset_selection",
    "smoothing_selection",
    "prompt_selection",
    "calibration_fitting",
    "threshold_tuning",
    "fusion_weight_tuning",
    "selective_policy_tuning",
}

# Historical disclosure: categories inspected during V7.4 ablation/qualification
V7_4_EXPOSED_ABLATION_CATEGORIES: Tuple[str, ...] = ("candle", "capsules", "pcb1")
V7_4_EXPOSED_FULL_VISA_CATEGORIES: Tuple[str, ...] = (
    "candle", "capsules", "cashew", "chewinggum", "fryum",
    "macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum",
)


class DataLeakageError(RuntimeError):
    """Raised when cross-partition data leakage or invalid test-set usage is detected."""


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _portable_relpath(path: str) -> str:
    try:
        rel = os.path.relpath(os.path.abspath(path), os.path.abspath(os.getcwd()))
        if not rel.startswith(".."):
            return rel.replace("\\", "/")
    except ValueError:
        pass
    return path.replace("\\", "/")


def deterministic_stratified_split(
    items: Sequence[Any],
    ratios: Dict[str, float],
    seed: int = 42,
    key_fn: Optional[Any] = None,
) -> Dict[str, List[Any]]:
    """
    Deterministically assigns `items` to named partitions according to `ratios`
    using a seeded shuffle (independent of filename ordering).
    Guarantees every item is assigned to exactly one partition.
    """
    if not items:
        return {k: [] for k in ratios}

    total_r = sum(ratios.values())
    if total_r <= 0:
        raise ValueError(f"Split ratios must sum to > 0, got {ratios}")

    # Sort canonically first so OS directory ordering cannot affect results
    ordered = sorted(items, key=key_fn if key_fn is not None else lambda x: str(x))
    rng = random.Random(seed)
    rng.shuffle(ordered)

    n = len(ordered)
    keys = list(ratios.keys())
    norm_ratios = [ratios[k] / total_r for k in keys]

    out: Dict[str, List[Any]] = {k: [] for k in keys}
    assigned = 0
    for idx, k in enumerate(keys):
        if idx == len(keys) - 1:
            chunk = ordered[assigned:]
        else:
            count = int(round(n * norm_ratios[idx]))
            # Ensure we don't starve remaining partitions when n >= len(keys)
            remaining_keys = len(keys) - idx - 1
            if n >= len(keys):
                count = max(1, min(count, n - assigned - remaining_keys))
            else:
                count = min(count, n - assigned)
            chunk = ordered[assigned : assigned + count]
            assigned += len(chunk)
        out[k] = chunk
    return out


def validate_no_partition_leakage(
    partition_samples: Dict[str, Sequence[ImageSample]],
    *,
    check_content_hash: bool = False,
) -> Dict[str, Any]:
    """
    Checks for overlap across partitions by:
      1. Canonical resolved image path
      2. Stable sample `image_id`
      3. Optional SHA-256 binary file content hash (catches renamed duplicates!)

    Raises `DataLeakageError` if any overlap is detected.
    """
    seen_paths: Dict[str, str] = {}
    seen_ids: Dict[str, str] = {}
    seen_hashes: Dict[str, Tuple[str, str]] = {}
    errors: List[str] = []

    for part_name, samples in partition_samples.items():
        for s in samples:
            canon_path = os.path.normcase(os.path.realpath(s.image_path))
            if canon_path in seen_paths and seen_paths[canon_path] != part_name:
                errors.append(
                    f"PATH_OVERLAP: '{_portable_relpath(s.image_path)}' appears in both "
                    f"'{seen_paths[canon_path]}' and '{part_name}'."
                )
            seen_paths[canon_path] = part_name

            if s.image_id in seen_ids and seen_ids[s.image_id] != part_name:
                errors.append(
                    f"SAMPLE_ID_OVERLAP: image_id '{s.image_id}' appears in both "
                    f"'{seen_ids[s.image_id]}' and '{part_name}'."
                )
            seen_ids[s.image_id] = part_name

            if check_content_hash and os.path.isfile(s.image_path):
                fh = _sha256_file(s.image_path)
                if fh in seen_hashes and seen_hashes[fh][0] != part_name:
                    errors.append(
                        f"CONTENT_HASH_OVERLAP: SHA-256 {fh[:12]}... matches between "
                        f"'{seen_hashes[fh][0]}' ({seen_hashes[fh][1]}) and '{part_name}' ({s.image_id})."
                    )
                seen_hashes[fh] = (part_name, s.image_id)

    if errors:
        raise DataLeakageError(
            f"Data leakage detected across partitions ({len(errors)} violation(s)): " + "; ".join(errors[:5])
        )

    return {
        "leakage_check_passed": True,
        "content_hash_checked": bool(check_content_hash),
        "unique_paths": len(seen_paths),
        "unique_sample_ids": len(seen_ids),
        "unique_content_hashes": len(seen_hashes) if check_content_hash else None,
        "partition_counts": {k: len(v) for k, v in partition_samples.items()},
    }


def validate_split_usage(partition_name: str, purpose: str) -> None:
    """
    Enforces that test (and risk-audit) partitions are NEVER used for model selection,
    hyperparameter tuning, prompt selection, calibration, or threshold tuning.
    """
    p_norm = partition_name.strip().lower()
    purp_norm = purpose.strip().lower()
    if p_norm == "test" and purp_norm in SELECTION_PURPOSES:
        raise DataLeakageError(
            f"TEST_SET_LEAKAGE_BLOCKED: Partition 'test' MUST NOT be used for '{purpose}'. "
            "Use 'val_select', 'val_calibration', or 'val_tuning' instead."
        )
    if p_norm == "val_risk_audit" and purp_norm in SELECTION_PURPOSES:
        raise DataLeakageError(
            f"AUDIT_SET_LEAKAGE_BLOCKED: Partition 'val_risk_audit' MUST NOT be used for '{purpose}'. "
            "The risk-audit partition must remain untouched until final risk auditing."
        )
    if p_norm == "test" and purp_norm == "risk_audit":
        raise DataLeakageError(
            "AUDIT_SET_LEAKAGE_BLOCKED: Final 'test' partition cannot substitute for an independent risk-audit set."
        )


@dataclass
class SplitGuard:
    """
    Stateful experiment guard that logs every partition access and enforces
    zero leakage between selection/tuning/calibration and final blind testing.
    """
    experiment_id: str
    partition_sample_ids: Dict[str, Set[str]] = field(default_factory=dict)
    access_log: List[Dict[str, str]] = field(default_factory=list)
    test_accessed: bool = False

    def register_partition(self, partition_name: str, sample_ids: Iterable[str]) -> None:
        id_set = set(sample_ids)
        for existing_name, existing_ids in self.partition_sample_ids.items():
            if existing_name == partition_name:
                continue
            overlap = existing_ids.intersection(id_set)
            if overlap:
                sample_preview = sorted(overlap)[:3]
                raise DataLeakageError(
                    f"SAMPLE_ID_OVERLAP: Partition '{partition_name}' shares {len(overlap)} sample(s) "
                    f"with '{existing_name}' (e.g. {sample_preview})."
                )
        self.partition_sample_ids[partition_name] = id_set

    def record_access(self, partition_name: str, purpose: str) -> None:
        validate_split_usage(partition_name, purpose)
        if partition_name.strip().lower() == "test":
            self.test_accessed = True
        elif self.test_accessed and purpose.strip().lower() in SELECTION_PURPOSES:
            raise DataLeakageError(
                f"POST_TEST_SELECTION_BLOCKED: Attempted '{purpose}' on '{partition_name}' "
                "AFTER the 'test' partition was already accessed in this experiment!"
            )
        self.access_log.append({
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "partition": partition_name,
            "purpose": purpose,
        })

    def assert_all_disjoint(self) -> bool:
        names = list(self.partition_sample_ids.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                ov = self.partition_sample_ids[names[i]].intersection(self.partition_sample_ids[names[j]])
                if ov:
                    raise DataLeakageError(
                        f"CROSS_PARTITION_OVERLAP: '{names[i]}' and '{names[j]}' share {len(ov)} sample(s)."
                    )
        return True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "partition_counts": {k: len(v) for k, v in self.partition_sample_ids.items()},
            "access_log": list(self.access_log),
            "test_accessed": self.test_accessed,
        }


def get_category_exposure_classification(dataset: str, category: str) -> Dict[str, Any]:
    """
    Honest historical exposure disclosure for previously examined V7.4 VisA categories.
    """
    ds = dataset.lower()
    cat = category.lower()
    if ds == "visa" and cat in V7_4_EXPOSED_ABLATION_CATEGORIES:
        return {
            "previously_exposed": True,
            "exposure_history": "V7.4_ablation_and_full12_test_exposure",
            "blind_holdout_eligible": False,
            "note": (
                f"visa/{cat} test metrics were used during V7.4 ablation selection. "
                "Cannot be represented as an untouched blind holdout category."
            ),
        }
    if ds == "visa" and cat in V7_4_EXPOSED_FULL_VISA_CATEGORIES:
        return {
            "previously_exposed": True,
            "exposure_history": "V7.4_full12_evaluation_reported",
            "blind_holdout_eligible": False,
            "note": (
                f"visa/{cat} was reported in V7.4 full-12 evaluation (not used for ablation selection, "
                "but previously inspected). Classified as re-evaluated historical public benchmark."
            ),
        }
    return {
        "previously_exposed": False,
        "exposure_history": "none_recorded",
        "blind_holdout_eligible": True,
        "note": f"{ds}/{cat} has no prior V7.4 test exposure recorded.",
    }


def save_split_manifest(
    dataset_name: str,
    split_protocol: str,
    seed: int,
    partition_samples: Dict[str, Sequence[ImageSample]],
    output_path: str,
    *,
    compute_hashes: bool = True,
    extra: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """
    Validates zero leakage, computes portable sample manifest + SHA-256 hash, and writes atomically.
    Returns (output_path, manifest_sha256).
    """
    audit = validate_no_partition_leakage(partition_samples, check_content_hash=compute_hashes)

    manifest_entries: List[Dict[str, Any]] = []
    for part_name in sorted(partition_samples.keys()):
        for s in sorted(partition_samples[part_name], key=lambda x: x.image_id):
            entry = {
                "sample_id": s.image_id,
                "category": s.category,
                "split": part_name,
                "is_anomaly": bool(s.is_anomaly),
                "defect_type": s.defect_type,
                "image_path": _portable_relpath(s.image_path),
                "mask_path": _portable_relpath(s.mask_path) if s.mask_path else None,
                "width": int(s.width),
                "height": int(s.height),
                "exposure": get_category_exposure_classification(dataset_name, s.category),
            }
            if compute_hashes and os.path.isfile(s.image_path):
                entry["image_sha256"] = _sha256_file(s.image_path)
            if compute_hashes and s.mask_path and os.path.isfile(s.mask_path):
                entry["mask_sha256"] = _sha256_file(s.mask_path)
            manifest_entries.append(entry)

    payload: Dict[str, Any] = {
        "schema_version": "8.0.0",
        "dataset_name": dataset_name,
        "split_protocol": split_protocol,
        "seed": int(seed),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "leakage_audit": audit,
        "total_samples": len(manifest_entries),
        "samples": manifest_entries,
    }
    if extra:
        payload.update(extra)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    tmp_path = f"{output_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, output_path)
    return output_path, _sha256_file(output_path)
