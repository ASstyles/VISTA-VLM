#!/usr/bin/env python3
"""
VISTA-VLM V7.3 Pretrained DINOv2 Inference Profiler & Optimization Benchmark.
=============================================================================
Profiles authentic pretrained `facebook/dinov2-small` end-to-end inference at
batch_size=1, measuring:
  - Image decode, resize, and normalization
  - DINOv2 backbone embedding + intermediate block extraction
  - Global-local fusion
  - Nominal memory-bank search
  - Progressive segmentation decoder
  - Anomaly map & unified scoring
  - Cold-start vs warm P50 / P95 / P99 / mean / FPS / RSS memory
Compares:
  1. Eager attention baseline (pretrained DINOv2)
  2. SDPA attention (pretrained DINOv2, default threads)
  3. Thread-count sweep (4, 6, 8, 12) on CPU
  4. Dynamic INT8 Linear quantization on CPU (with accuracy/cosine parity check)
Saves raw measured JSON to experiments/v7_3/inference_profile.json.
"""

from __future__ import annotations

import copy
import io
import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from vista_vlm.data.transforms import VISTATransform
from vista_vlm.models.vista_model import VISTAAnomalyModel
from vista_vlm.optimization.benchmark import get_hardware_summary, profile_components


def _sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _measure_preproc(size: int = 518, runs: int = 12) -> Dict[str, float]:
    # Encode a synthetic PNG once in memory, then time decode + resize + normalize
    buf = io.BytesIO()
    Image.fromarray((np.random.RandomState(42).rand(600, 800, 3) * 255).astype(np.uint8)).save(buf, format="PNG")
    raw_bytes = buf.getvalue()
    tf = VISTATransform(image_size=size, is_training=False)
    # Warmup
    for _ in range(3):
        im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        _ = tf(im)
    ts: List[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        _ = tf(im)
        ts.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(ts, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
    }


def _measure_e2e(model: VISTAAnomalyModel, x: torch.Tensor, device: str, warmup: int = 3, runs: int = 10) -> Dict[str, Any]:
    with torch.inference_mode():
        _sync(device)
        t0 = time.perf_counter()
        out = model(x)
        _sync(device)
        cold_ms = (time.perf_counter() - t0) * 1000.0

        for _ in range(max(0, warmup - 1)):
            out = model(x)
        _sync(device)

        ts: List[float] = []
        for _ in range(runs):
            _sync(device)
            t1 = time.perf_counter()
            out = model(x)
            _sync(device)
            ts.append((time.perf_counter() - t1) * 1000.0)

    arr = np.asarray(ts, dtype=np.float64)
    mem_mb = None
    try:
        import psutil
        mem_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2), 2)
    except Exception:
        pass

    return {
        "cold_start_ms": round(cold_ms, 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "throughput_fps": round(1000.0 / max(1e-6, float(np.mean(arr))), 2),
        "process_rss_mb": mem_mb,
        "_out": out,
    }


def _parity(ref: Dict[str, Any], cand: Dict[str, Any]) -> Dict[str, float]:
    s_diff = float((ref["image_score"] - cand["image_score"]).abs().max().item())
    m_diff = float((ref["anomaly_map"] - cand["anomaly_map"]).abs().max().item())
    m_cos = float(
        F.cosine_similarity(
            ref["anomaly_map"].reshape(1, -1),
            cand["anomaly_map"].reshape(1, -1),
        ).item()
    )
    return {
        "max_image_score_diff": round(s_diff, 8),
        "max_anomaly_map_diff": round(m_diff, 8),
        "anomaly_map_cosine_similarity": round(m_cos, 6),
    }


def main():
    os.makedirs("experiments/v7_3", exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    default_threads = torch.get_num_threads()

    print(f"Building pretrained VISTA-VLM V7.3 on device={device} (threads={default_threads})...")
    model_sdpa = VISTAAnomalyModel(
        image_size=518,
        coreset_max_patches=1500,
        pretrained=True,
        backbone_offline_only=True,
        backbone_attn_implementation="sdpa",
    ).eval().to(device)
    model_sdpa.nominal_memory.fit(torch.randn(1600, 768), category="candle", device=device)

    x = torch.randn(1, 3, 518, 518, device=device)
    results: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "backbone_provenance": model_sdpa.get_backbone_provenance(),
        "hardware": get_hardware_summary(device),
        "preprocessing_decode_resize_norm": _measure_preproc(518, runs=12),
        "variants": {},
    }

    # 1. Pretrained SDPA component breakdown
    print("Profiling V7.3 pretrained SDPA components...")
    results["v7_3_sdpa_component_profile"] = profile_components(
        model_sdpa, input_size=518, num_warmup=3, num_runs=10, device=device
    )
    sdpa_run = _measure_e2e(model_sdpa, x, device=device, warmup=3, runs=10)
    ref_out = sdpa_run.pop("_out")
    results["variants"]["v7_3_pretrained_sdpa_default"] = {
        "threads": default_threads,
        **sdpa_run,
        "retained": True,
        "note": "Official facebook/dinov2-small with SDPA attention",
    }

    # 2. Pretrained Eager baseline comparison
    print("Profiling V7.3 pretrained eager attention baseline...")
    model_eager = VISTAAnomalyModel(
        image_size=518,
        coreset_max_patches=1500,
        pretrained=True,
        backbone_offline_only=True,
        backbone_attn_implementation="eager",
    ).eval().to(device)
    model_eager.fusion.load_state_dict(model_sdpa.fusion.state_dict())
    model_eager.decoder.load_state_dict(model_sdpa.decoder.state_dict())
    model_eager.global_head.load_state_dict(model_sdpa.global_head.state_dict())
    model_eager.nominal_memory.load_state_dict(model_sdpa.nominal_memory.state_dict(), device=device)
    eager_run = _measure_e2e(model_eager, x, device=device, warmup=3, runs=8)
    eager_out = eager_run.pop("_out")
    results["variants"]["v7_3_pretrained_eager_default"] = {
        "threads": default_threads,
        **eager_run,
        "parity_vs_sdpa": _parity(ref_out, eager_out),
        "retained": False,
        "note": "Official facebook/dinov2-small with eager attention (baseline)",
    }
    del model_eager

    # 3. CPU thread sweep + dynamic INT8 Linear quantization experiment
    if device == "cpu":
        results["thread_sweep"] = {}
        for nt in [4, 6, 8, 12]:
            torch.set_num_threads(nt)
            tr = _measure_e2e(model_sdpa, x, device=device, warmup=2, runs=6)
            tr.pop("_out")
            results["thread_sweep"][f"threads_{nt}"] = tr
            print(f"  threads={nt}: p50={tr['p50_ms']}ms p95={tr['p95_ms']}ms fps={tr['throughput_fps']}")
        torch.set_num_threads(default_threads)

        # Dynamic INT8 quantization test on CPU backbone (note deprecation warning tolerance)
        try:
            print("Testing CPU dynamic INT8 Linear quantization on pretrained DINOv2 encoder...")
            model_q = copy.deepcopy(model_sdpa).eval()
            model_q.encoder.model = torch.ao.quantization.quantize_dynamic(
                model_q.encoder.model, {torch.nn.Linear}, dtype=torch.qint8
            )
            q_run = _measure_e2e(model_q, x, device=device, warmup=2, runs=6)
            q_out = q_run.pop("_out")
            parity = _parity(ref_out, q_out)
            results["variants"]["v7_3_pretrained_dynamic_int8_cpu"] = {
                "threads": default_threads,
                **q_run,
                "parity_vs_sdpa": parity,
                "retained": False,
                "note": "Experimental dynamic INT8 Linear quantization (CPU only; check parity before retention)",
            }
            del model_q
        except Exception as exc:
            results["variants"]["v7_3_pretrained_dynamic_int8_cpu"] = {
                "status": "FAILED",
                "error": str(exc),
                "retained": False,
            }

    best_p95 = sdpa_run["p95_ms"]
    eager_p50 = results["variants"]["v7_3_pretrained_eager_default"]["p50_ms"]
    results["summary"] = {
        "device": device,
        "eager_p50_ms": eager_p50,
        "sdpa_p50_ms": sdpa_run["p50_ms"],
        "sdpa_p95_ms": best_p95,
        "sdpa_speedup_vs_eager_pct": round(100.0 * (eager_p50 - sdpa_run["p50_ms"]) / max(1e-6, eager_p50), 2),
        "meets_100ms_target": bool(best_p95 < 100.0),
        "gpu_status": "NOT_RUN (CUDA PyTorch wheel unavailable in current Python 3.14 environment; RTX 2050 4GB detected physically)",
        "onnx_status": "NOT_RUN (onnx / onnxruntime not installed)",
        "tensorrt_status": "NOT_RUN (tensorrt not installed)",
    }

    out_path = "experiments/v7_3/inference_profile.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved V7.3 inference profile to {out_path}")
    print(json.dumps(results["summary"], indent=2))


if __name__ == "__main__":
    main()
