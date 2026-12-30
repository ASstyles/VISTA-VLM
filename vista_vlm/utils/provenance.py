"""
VISTA-VLM V7.3 Research Provenance & Reproducibility Manifest Utilities.
=========================================================================
Replaces V7.2's single ambiguous `source_commit = git rev-parse HEAD` with
strict, machine-verifiable provenance separating:
  1. Model source commit
  2. Evaluation code commit
  3. Dataset manifest SHA-256 & provenance
  4. Model checkpoint SHA-256 & pretrained backbone identity/revision/SHA-256
  5. Configuration & calibration artifact SHA-256 digests
  6. Working-tree cleanliness (`git_dirty` -> marks provisional if dirty)
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

import vista_vlm

REQUIRED_PROVENANCE_FIELDS = [
    "experiment_id",
    "vista_version",
    "evaluation_code_commit",
    "model_source_commit",
    "model_checkpoint_sha256",
    "backbone_model_id",
    "backbone_revision",
    "backbone_checkpoint_sha256",
    "backbone_weights_status",
    "dataset_provenance",
    "dataset_manifest_sha256",
    "config_sha256",
    "calibration_sha256",
    "artifact_type",
    "memory_bank_sha256",
    "seed",
    "epochs_budget",
    "epochs_completed",
    "device",
    "hardware_summary",
    "python_version",
    "torch_version",
    "timestamp",
    "git_dirty",
    "is_provisional",
    "reproduce_command",
]


def compute_file_sha256(path: Optional[str]) -> Optional[str]:
    """Computes SHA-256 hex digest of a local file, returning None if path missing."""
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_dict_sha256(payload: Dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def is_git_dirty() -> bool:
    """Returns True if tracked modifications OR untracked files exist in the Git working tree."""
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return len(out) > 0
    except Exception:
        return True


def build_experiment_id(prefix: str, seed: int, config_sha256: str, timestamp: Optional[str] = None) -> str:
    ts = timestamp or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    digest = hashlib.sha256(f"{prefix}:{seed}:{config_sha256}:{ts}".encode("utf-8")).hexdigest()[:8]
    return f"{prefix}_{ts}_s{seed}_{digest}"


def build_provenance_metadata(
    *,
    experiment_prefix: str = "v8_1",
    model_source_commit: Optional[str] = None,
    evaluation_code_commit: Optional[str] = None,
    model_checkpoint_path: Optional[str] = None,
    model_checkpoint_sha256: Optional[str] = None,
    memory_bank_path: Optional[str] = None,
    memory_bank_sha256: Optional[str] = None,
    artifact_type: str = "learned_model_checkpoint",
    backbone_info: Optional[Dict[str, Any]] = None,
    dataset_provenance: str,
    dataset_manifest_path: Optional[str] = None,
    dataset_manifest_sha256: Optional[str] = None,
    config_path: Optional[str] = None,
    config_sha256: Optional[str] = None,
    calibration_path: Optional[str] = None,
    calibration_sha256: Optional[str] = None,
    seed: int = 42,
    epochs_budget: int = 0,
    epochs_completed: int = 0,
    device: str = "cpu",
    hardware_summary: str = "unknown",
    reproduce_command: str = "",
    allow_dirty: bool = True,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Constructs a complete, validated V8.0 research provenance record."""
    eval_commit = evaluation_code_commit or get_git_commit()
    model_commit = model_source_commit or eval_commit
    dirty = is_git_dirty()
    if dirty and not allow_dirty:
        raise RuntimeError(
            "Refusing to emit a non-provisional final qualification manifest from a dirty Git working tree. "
            "Commit all evaluation code changes first or pass allow_dirty=True to mark the run provisional."
        )

    b_info = backbone_info or {}
    cfg_hash = config_sha256 or compute_file_sha256(config_path) or "missing"
    ckpt_hash = model_checkpoint_sha256 or compute_file_sha256(model_checkpoint_path) or "none"
    mem_hash = memory_bank_sha256 or compute_file_sha256(memory_bank_path) or "none"
    man_hash = dataset_manifest_sha256 or compute_file_sha256(dataset_manifest_path) or "missing"
    cal_hash = calibration_sha256 or compute_file_sha256(calibration_path) or "none"

    ts_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    ts_compact = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())

    sw_versions: Dict[str, str] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
    }
    for pkg_name in ("transformers", "numpy", "scipy", "sklearn", "cv2", "PIL"):
        try:
            mod = __import__(pkg_name)
            sw_versions[pkg_name] = str(getattr(mod, "__version__", "unknown"))
        except Exception:
            pass

    record: Dict[str, Any] = {
        "experiment_id": build_experiment_id(experiment_prefix, seed, cfg_hash, ts_compact),
        "vista_version": vista_vlm.__version__,
        "evaluation_code_commit": eval_commit,
        "model_source_commit": model_commit,
        "artifact_type": artifact_type,
        "model_checkpoint_sha256": ckpt_hash,
        "memory_bank_sha256": mem_hash,
        "backbone_model_id": b_info.get("model_id", "unknown"),
        "backbone_revision": b_info.get("revision", "unknown"),
        "backbone_checkpoint_sha256": b_info.get("checkpoint_sha256", "unknown"),
        "backbone_weights_status": b_info.get("weights_status", "unknown"),
        "dataset_provenance": dataset_provenance,
        "dataset_manifest_sha256": man_hash,
        "config_path": config_path,
        "config_sha256": cfg_hash,
        "calibration_sha256": cal_hash,
        "seed": int(seed),
        "epochs_budget": int(epochs_budget),
        "epochs_completed": int(epochs_completed),
        "device": device,
        "hardware_summary": hardware_summary,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "software_versions": sw_versions,
        "timestamp": ts_iso,
        "git_dirty": bool(dirty),
        "is_provisional": bool(dirty),
        "reproduce_command": reproduce_command,
    }
    if extra:
        record.update(extra)
    return record


def validate_provenance_record(
    record: Dict[str, Any],
    *,
    require_clean_git: bool = False,
    require_pretrained: bool = False,
    require_checkpoint_hash: bool = False,
    file_hash_checks: Optional[Dict[str, str]] = None,
) -> Tuple[bool, List[str]]:
    """
    Validates completeness and cryptographic integrity of a provenance manifest.
    Rejects missing required fields, random test-only backbones in research runs,
    missing checkpoint hashes, and dirty final qualifications.
    """
    errors: List[str] = []
    for field in REQUIRED_PROVENANCE_FIELDS:
        if field not in record or record[field] is None or record[field] == "":
            errors.append(f"MISSING_FIELD: '{field}' is absent or empty.")

    if require_clean_git and record.get("git_dirty", True):
        errors.append("DIRTY_WORKING_TREE: Final qualification requires a clean committed Git tree (git_dirty=False).")

    if require_pretrained:
        ws = record.get("backbone_weights_status", "")
        if ws != "pretrained_verified":
            errors.append(
                f"INVALID_BACKBONE_STATUS: Research qualification requires backbone_weights_status='pretrained_verified', got '{ws}'."
            )

    if require_checkpoint_hash:
        ch = str(record.get("model_checkpoint_sha256", ""))
        if len(ch) != 64 or not all(c in "0123456789abcdef" for c in ch.lower()):
            errors.append(f"INVALID_CHECKPOINT_HASH: Expected 64-char SHA-256 hex digest, got '{ch}'.")

    if file_hash_checks:
        for hash_field, file_path in file_hash_checks.items():
            expected = record.get(hash_field)
            actual = compute_file_sha256(file_path)
            if actual is None:
                errors.append(f"MISSING_ARTIFACT: File '{file_path}' referenced by '{hash_field}' not found.")
            elif expected != actual:
                errors.append(f"HASH_MISMATCH: '{hash_field}' expected {expected}, got {actual} for {file_path}.")

    return len(errors) == 0, errors
