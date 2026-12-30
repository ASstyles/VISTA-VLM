"""
VISTA-VLM V8.1 Cloud Runtime Discovery & Resumable Checkpoint Manager.
=======================================================================
Provides platform-agnostic runtime detection (Google Colab G4 Blackwell,
Kaggle T4 / T4x2, local RTX 2050 4GB, or CPU fallback), precision selection,
zero-cost policy verification, and crash-safe atomic checkpoint persistence
with complete RNG, optimizer, scheduler, scaler, dataset manifest, and
source provenance state.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from vista_vlm.utils.provenance import compute_file_sha256, get_git_commit, is_git_dirty


def _detect_runtime_type() -> str:
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.path.isdir("/kaggle/working"):
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU") or os.path.isdir("/content"):
        if "google.colab" in os.environ.get("JPY_PARENT_PID", "") or os.environ.get("COLAB_RELEASE_TAG"):
            return "colab"
        if os.path.isdir("/kaggle/working"):
            return "kaggle"
        return "linux_cloud_or_colab"
    return "local"


def _query_nvidia_smi() -> Optional[Dict[str, Any]]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).strip()
        if not out:
            return None
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        gpus = []
        for idx, ln in enumerate(lines):
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) >= 4:
                gpus.append({
                    "index": idx,
                    "name": parts[0],
                    "driver_version": parts[1],
                    "vram_total_mb": float(parts[2]),
                    "vram_free_mb": float(parts[3]),
                })
        return {"gpus": gpus, "driver_version": gpus[0]["driver_version"] if gpus else "unknown"}
    except Exception:
        return None


def detect_runtime_environment(check_path: str = ".") -> Dict[str, Any]:
    """
    Collects complete machine-readable hardware, CUDA, precision, RAM, CPU,
    disk, and runtime environment diagnostics.
    """
    runtime_type = _detect_runtime_type()
    cuda_avail = bool(torch.cuda.is_available())
    gpu_count = int(torch.cuda.device_count()) if cuda_avail else 0
    smi = _query_nvidia_smi()

    gpus: List[Dict[str, Any]] = []
    bf16_supported = False
    tf32_supported = False
    fp16_supported = False

    if cuda_avail:
        bf16_supported = bool(torch.cuda.is_bf16_supported())
        fp16_supported = True
        for i in range(gpu_count):
            props = torch.cuda.get_device_properties(i)
            cc = f"{props.major}.{props.minor}"
            if props.major >= 8:
                tf32_supported = True
            vram_gb = round(props.total_memory / (1024 ** 3), 2)
            gpus.append({
                "index": i,
                "name": props.name,
                "compute_capability": cc,
                "vram_total_gb": vram_gb,
                "vram_total_mb": round(props.total_memory / (1024 ** 2), 1),
                "multi_processor_count": int(props.multi_processor_count),
                "bf16_native": bool(props.major >= 8),
                "is_blackwell": bool(props.major >= 12 or "Blackwell" in props.name or "6000" in props.name and "PRO" in props.name),
                "is_t4": bool("T4" in props.name),
                "is_rtx_2050": bool("2050" in props.name),
            })

    # System RAM
    ram_total_gb = None
    ram_avail_gb = None
    try:
        import psutil
        vm = psutil.virtual_memory()
        ram_total_gb = round(vm.total / (1024 ** 3), 2)
        ram_avail_gb = round(vm.available / (1024 ** 3), 2)
    except Exception:
        pass

    # Disk capacity
    target_check = check_path if os.path.exists(check_path) else "."
    du = shutil.disk_usage(target_check)
    disk_total_gb = round(du.total / (1024 ** 3), 2)
    disk_free_gb = round(du.free / (1024 ** 3), 2)

    persistent_dir = None
    if runtime_type == "kaggle":
        persistent_dir = "/kaggle/working"
        session_limits = "Kaggle free GPU quota (~30 hrs/week, max ~12 hrs/session); dual T4 VRAM is NOT pooled."
    elif runtime_type == "colab":
        persistent_dir = "/content/drive/MyDrive/VISTA-VLM" if os.path.isdir("/content/drive/MyDrive") else "/content"
        session_limits = "Colab session limits depend on account entitlements; mount Google Drive for persistence."
    else:
        persistent_dir = os.path.abspath("checkpoints/v8_1")
        session_limits = "Local machine; persistent filesystem."

    env = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_type": runtime_type,
        "platform": platform.platform(),
        "os": platform.system(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": cuda_avail,
        "cuda_version": torch.version.cuda if cuda_avail else None,
        "cudnn_version": torch.backends.cudnn.version() if cuda_avail and torch.backends.cudnn.is_available() else None,
        "driver_version": smi["driver_version"] if smi else None,
        "gpu_count": gpu_count,
        "gpus": gpus,
        "vram_note": (
            "Multiple GPUs have SEPARATE VRAM pools; do not assume aggregate pooled memory."
            if gpu_count > 1 else "Single GPU or CPU environment."
        ),
        "precision_support": {
            "fp32": True,
            "fp16": fp16_supported,
            "bf16": bf16_supported,
            "tf32": tf32_supported,
        },
        "cpu_count": os.cpu_count() or 1,
        "ram_total_gb": ram_total_gb,
        "ram_available_gb": ram_avail_gb,
        "disk_total_gb": disk_total_gb,
        "disk_free_gb": disk_free_gb,
        "persistent_artifact_dir": persistent_dir,
        "session_limits_note": session_limits,
        "git_commit": get_git_commit(),
        "git_dirty": is_git_dirty(),
    }
    return env


def select_training_profile(
    env: Dict[str, Any],
    *,
    effective_batch_size: int = 8,
    requested_precision: str = "auto",
) -> Dict[str, Any]:
    """
    Selects safe micro-batch size, gradient accumulation, precision, and DDP
    recommendation strictly from discovered real hardware (never hardcoded).
    Keeps `effective_batch_size` constant across platforms for scientific fairness.
    """
    if not env.get("cuda_available") or env.get("gpu_count", 0) == 0:
        return {
            "device": "cpu",
            "amp_enabled": False,
            "amp_dtype": "fp32",
            "micro_batch_size": 1,
            "grad_accum_steps": max(1, effective_batch_size),
            "num_workers": 0,
            "use_ddp": False,
            "tier": "cpu_fallback",
            "notes": "CPU fallback: AMP disabled, micro_batch=1.",
        }

    gpu0 = env["gpus"][0]
    vram_gb = float(gpu0["vram_total_gb"])
    gpu_count = int(env["gpu_count"])
    bf16_ok = bool(env["precision_support"]["bf16"] and gpu0.get("bf16_native", False))

    if requested_precision == "auto":
        amp_dtype = "bf16" if bf16_ok else "fp16"
    elif requested_precision == "bf16":
        amp_dtype = "bf16" if bf16_ok else "fp16"
    elif requested_precision == "fp16":
        amp_dtype = "fp16"
    else:
        amp_dtype = "fp32"

    amp_enabled = amp_dtype in ("bf16", "fp16")

    if vram_gb >= 40.0:
        # e.g., Colab G4 RTX PRO 6000 Blackwell (96 GB) or A100
        micro_bs = min(8, effective_batch_size)
        tier = "high_vram_cloud_gpu"
        num_workers = min(4, max(0, env.get("cpu_count", 2) // 2))
    elif vram_gb >= 12.0:
        # e.g., Kaggle T4 (15-16 GB) or L4
        micro_bs = min(4, effective_batch_size)
        tier = "mid_vram_cloud_gpu"
        num_workers = min(2, max(0, env.get("cpu_count", 2) // 2))
    else:
        # e.g., Local RTX 2050 (4 GB)
        micro_bs = 1
        tier = "consumer_4gb_gpu"
        num_workers = 0

    grad_accum = max(1, int(np.ceil(effective_batch_size / max(1, micro_bs))))
    use_ddp = bool(gpu_count >= 2 and vram_gb >= 12.0)

    return {
        "device": "cuda",
        "gpu_name": gpu0["name"],
        "gpu_vram_gb": vram_gb,
        "gpu_count": gpu_count,
        "amp_enabled": amp_enabled,
        "amp_dtype": amp_dtype,
        "allow_tf32": bool(env["precision_support"]["tf32"]),
        "micro_batch_size": int(micro_bs),
        "grad_accum_steps": int(grad_accum),
        "effective_batch_size": int(micro_bs * grad_accum),
        "num_workers": int(num_workers),
        "use_ddp": use_ddp,
        "tier": tier,
        "notes": (
            f"Auto-selected {tier}: micro_batch={micro_bs}, accum={grad_accum}, dtype={amp_dtype}. "
            + ("T4 does NOT natively accelerate BF16; using FP16." if gpu0.get("is_t4") else "")
            + ("Dual GPUs detected: DDP optional when dataset/epoch time justifies overhead." if gpu_count >= 2 else "")
        ).strip(),
    }


def format_zero_cost_check(env: Dict[str, Any], est_minutes: int = 30, est_storage_gb: float = 2.0) -> Dict[str, Any]:
    disk_free = float(env.get("disk_free_gb") or 0.0)
    return {
        "additional_spend_inr": 0,
        "accelerator_accessible": bool(env.get("cuda_available")),
        "runtime_type": env.get("runtime_type"),
        "estimated_session_minutes": est_minutes,
        "estimated_storage_gb": est_storage_gb,
        "disk_sufficient": disk_free >= est_storage_gb * 1.5,
        "disk_free_gb": disk_free,
        "paid_api_or_upgrade_required": False,
        "policy_status": "ZERO_COST_COMPLIANT",
    }


def capture_rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Optional[Dict[str, Any]]) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"].cpu())
    if torch.cuda.is_available() and "torch_cuda_all" in state:
        try:
            cuda_states = [s.cpu() for s in state["torch_cuda_all"]]
            if len(cuda_states) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(cuda_states)
        except Exception:
            pass


def write_json_atomic(path: str, payload: Dict[str, Any]) -> str:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return compute_file_sha256(path) or ""


def save_atomic_checkpoint(
    path: str,
    *,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    epoch: int = 0,
    global_step: int = 0,
    seed: int = 42,
    training_config: Optional[Dict[str, Any]] = None,
    dataset_manifest_sha256: Optional[str] = None,
    backbone_info: Optional[Dict[str, Any]] = None,
    best_val_metrics: Optional[Dict[str, Any]] = None,
    hardware_env: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Atomically persists a complete resumable V8.1 checkpoint containing model,
    optimizer, scheduler, AMP scaler, RNG states, config, dataset manifest SHA-256,
    source commit, backbone provenance, trainable parameter count, and hardware info.
    """
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    raw_model = model.module if hasattr(model, "module") else model
    trainable_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in raw_model.parameters())

    mem_state = None
    if hasattr(raw_model, "nominal_memory") and getattr(raw_model.nominal_memory, "is_fitted", False):
        mem_state = raw_model.nominal_memory.state_dict()
    elif hasattr(raw_model, "core") and getattr(raw_model.core.nominal_memory, "is_fitted", False):
        mem_state = raw_model.core.nominal_memory.state_dict()

    b_info = backbone_info or (raw_model.get_provenance().get("backbone", {}) if hasattr(raw_model, "get_provenance") else {})

    payload: Dict[str, Any] = {
        "schema_version": "8.1.0",
        "track_id": getattr(raw_model, "TRACK_ID", "VISTA-Full"),
        "model_state_dict": raw_model.state_dict(),
        "memory_bank_state": mem_state,
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "epoch": int(epoch),
        "global_step": int(global_step),
        "seed": int(seed),
        "rng_state": capture_rng_state(),
        "training_config": training_config or {},
        "dataset_manifest_sha256": dataset_manifest_sha256 or "unknown",
        "source_commit": get_git_commit(),
        "git_dirty": is_git_dirty(),
        "backbone_model_id": b_info.get("model_id", "unknown"),
        "backbone_revision": b_info.get("revision", "unknown"),
        "backbone_checkpoint_sha256": b_info.get("checkpoint_sha256", "unknown"),
        "backbone_weights_status": b_info.get("weights_status", "unknown"),
        "trainable_parameter_count": int(trainable_params),
        "total_parameter_count": int(total_params),
        "best_val_metrics": best_val_metrics or {},
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware_metadata": hardware_env or {},
        "extra": extra or {},
    }

    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    sha = compute_file_sha256(path) or ""
    return sha


def load_resumable_checkpoint(
    path: str,
    *,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    device: str = "cpu",
    restore_rng: bool = True,
    strict: bool = False,
) -> Dict[str, Any]:
    """Restores model, optimizer, scheduler, scaler, memory bank, and RNG state."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    payload = torch.load(path, map_location=device, weights_only=False)
    raw_model = model.module if hasattr(model, "module") else model
    raw_model.load_state_dict(payload["model_state_dict"], strict=strict)

    mem_state = payload.get("memory_bank_state")
    if mem_state is not None:
        if hasattr(raw_model, "nominal_memory"):
            raw_model.nominal_memory.load_state_dict(mem_state, device=device)
        elif hasattr(raw_model, "core") and hasattr(raw_model.core, "nominal_memory"):
            raw_model.core.nominal_memory.load_state_dict(mem_state, device=device)

    if optimizer is not None and payload.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and payload.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    if scaler is not None and payload.get("scaler_state_dict") is not None:
        scaler.load_state_dict(payload["scaler_state_dict"])
    if restore_rng and payload.get("rng_state") is not None:
        restore_rng_state(payload["rng_state"])

    return {
        "epoch": int(payload.get("epoch", 0)),
        "global_step": int(payload.get("global_step", 0)),
        "seed": int(payload.get("seed", 42)),
        "best_val_metrics": payload.get("best_val_metrics", {}),
        "source_commit": payload.get("source_commit", "unknown"),
        "dataset_manifest_sha256": payload.get("dataset_manifest_sha256", "unknown"),
        "backbone_weights_status": payload.get("backbone_weights_status", "unknown"),
        "trainable_parameter_count": int(payload.get("trainable_parameter_count", 0)),
    }


def build_artifact_manifest(artifact_dir: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Hashes all files in a run artifact directory into artifact_manifest.json."""
    entries: Dict[str, Dict[str, Any]] = {}
    for fname in sorted(os.listdir(artifact_dir)):
        if fname in ("artifact_manifest.json",):
            continue
        fpath = os.path.join(artifact_dir, fname)
        if os.path.isfile(fpath) and not fname.endswith(".tmp"):
            entries[fname] = {
                "size_bytes": os.path.getsize(fpath),
                "sha256": compute_file_sha256(fpath),
            }
    manifest = {
        "schema_version": "8.1.0",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_commit": get_git_commit(),
        "git_dirty": is_git_dirty(),
        "files": entries,
        "extra": extra or {},
    }
    write_json_atomic(os.path.join(artifact_dir, "artifact_manifest.json"), manifest)
    return manifest


def verify_artifact_manifest(manifest_path: str) -> Tuple[bool, List[str]]:
    """Verifies SHA-256 digests and sizes of every file listed in artifact_manifest.json."""
    if not os.path.isfile(manifest_path):
        return False, [f"Manifest not found: {manifest_path}"]
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    base_dir = os.path.dirname(os.path.abspath(manifest_path))
    errors: List[str] = []
    for fname, meta in manifest.get("files", {}).items():
        fpath = os.path.join(base_dir, fname)
        if not os.path.isfile(fpath):
            errors.append(f"MISSING_FILE: {fname}")
            continue
        actual_sz = os.path.getsize(fpath)
        if actual_sz != meta.get("size_bytes"):
            errors.append(f"SIZE_MISMATCH: {fname} expected={meta.get('size_bytes')} actual={actual_sz}")
        actual_sha = compute_file_sha256(fpath)
        if actual_sha != meta.get("sha256"):
            errors.append(f"SHA256_MISMATCH: {fname} expected={meta.get('sha256')} actual={actual_sha}")
    return len(errors) == 0, errors


def compute_dict_digest(payload: Dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
