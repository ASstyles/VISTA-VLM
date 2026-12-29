"""
VISTA-VLM Inference Performance Profiling & Benchmarking Suite (V7.2).
======================================================================
Measures cold-start and warm single-image / batched latency with strict
per-component attribution (backbone, memory search, fusion, decoder, scoring,
end-to-end), hardware/software metadata, and optional CUDA synchronization.
"""

from __future__ import annotations

import os
import platform
import time
from typing import Any, Dict, List

import numpy as np
import torch

from vista_vlm.models.vista_model import VISTAAnomalyModel
from vista_vlm.optimization.exporter import get_model_footprint


def _sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _summarize_ms(samples: List[float]) -> Dict[str, float]:
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2) if len(arr) >= 10 else round(float(np.max(arr)), 2),
        "min_ms": round(float(np.min(arr)), 2),
        "max_ms": round(float(np.max(arr)), 2),
    }


def get_hardware_summary(device: str = "cpu") -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "device": device,
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "cpu_count": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info["cuda_device_name"] = torch.cuda.get_device_name(0)
    return info


def profile_components(
    model: VISTAAnomalyModel,
    input_size: int = 518,
    num_warmup: int = 3,
    num_runs: int = 12,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Profiles each inference stage independently on single-image (batch_size=1) inputs.
    Reports cold-start latency separately from warm P50/P95/P99 latency.
    """
    model.to(device)
    model.eval()
    x = torch.randn(1, 3, input_size, input_size, device=device)

    # Cold-start measurement (first forward before warmup)
    with torch.inference_mode():
        _sync(device)
        t_cold_0 = time.perf_counter()
        _ = model(x)
        _sync(device)
        cold_start_ms = round((time.perf_counter() - t_cold_0) * 1000.0, 2)

    # Warmup
    with torch.inference_mode():
        for _ in range(num_warmup):
            _ = model(x)
        _sync(device)

    def _time_fn(fn):
        ts: List[float] = []
        out = None
        with torch.inference_mode():
            for _ in range(num_runs):
                _sync(device)
                t0 = time.perf_counter()
                out = fn()
                _sync(device)
                ts.append((time.perf_counter() - t0) * 1000.0)
        return out, _summarize_ms(ts)

    feat_dict, backbone_stats = _time_fn(lambda: model.encoder(x))
    pf = feat_dict["patch_features"]
    cf = feat_dict["cls_features"]
    gcls = feat_dict["global_cls"]

    if model.nominal_memory.is_fitted:
        mem_out, memory_stats = _time_fn(lambda: model.compute_memory_guide(pf))
        guide_map, _, raw_mem = mem_out
    else:
        guide_map, raw_mem = None, None
        memory_stats = {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}

    fused, fusion_stats = _time_fn(lambda: model.fusion(pf, cf))
    logits, decoder_stats = _time_fn(
        lambda: model.decoder(fused, skips=pf, guide_map=guide_map, out_size=(input_size, input_size))
    )

    def _scoring():
        neural_map = torch.sigmoid(logits)
        if guide_map is not None:
            g_up = torch.nn.functional.interpolate(guide_map, size=(input_size, input_size), mode="bilinear", align_corners=False)
            amap = (1.0 - model.memory_fusion_weight) * neural_map + model.memory_fusion_weight * g_up
        else:
            amap = neural_map
        head_s = model.global_head(gcls).squeeze(-1)
        return model.compute_image_score(amap, head_s, raw_memory_distance=raw_mem)

    _, scoring_stats = _time_fn(_scoring)
    _, e2e_stats = _time_fn(lambda: model(x))

    return {
        "hardware": get_hardware_summary(device),
        "input_resolution": f"{input_size}x{input_size}",
        "batch_size": 1,
        "num_warmup": num_warmup,
        "num_runs": num_runs,
        "cold_start_ms": cold_start_ms,
        "components": {
            "backbone": backbone_stats,
            "memory_search": memory_stats,
            "fusion": fusion_stats,
            "decoder": decoder_stats,
            "scoring_and_map": scoring_stats,
            "end_to_end": e2e_stats,
        },
        "throughput_fps": round(1000.0 / max(1e-6, e2e_stats["mean_ms"]), 2),
    }


def benchmark_inference(
    model: VISTAAnomalyModel,
    input_size: int = 518,
    batch_sizes: List[int] = [1, 2, 4],
    num_warmup: int = 3,
    num_runs: int = 10,
    device: str = "cpu"
) -> Dict[str, Any]:
    """
    Profiles inference latency (P50, P95, P99, mean, min, max) and throughput (FPS)
    using torch.inference_mode() and proper synchronization.
    """
    model.to(device)
    model.eval()

    results: Dict[str, Any] = {
        "footprint": get_model_footprint(model),
        "hardware": get_hardware_summary(device),
        "device": device,
        "input_resolution": f"{input_size}x{input_size}",
        "num_warmup": num_warmup,
        "num_runs": num_runs,
        "batch_profiles": {},
    }

    with torch.inference_mode():
        for bs in batch_sizes:
            dummy_input = torch.randn(bs, 3, input_size, input_size, device=device)

            # Cold start for this batch shape
            _sync(device)
            tc0 = time.perf_counter()
            _ = model(dummy_input)
            _sync(device)
            cold_ms = round((time.perf_counter() - tc0) * 1000.0, 2)

            # Warmup
            for _ in range(max(0, num_warmup - 1)):
                _ = model(dummy_input)
            _sync(device)

            # Timed runs
            latencies: List[float] = []
            for _ in range(num_runs):
                _sync(device)
                t0 = time.perf_counter()
                _ = model(dummy_input)
                _sync(device)
                latencies.append((time.perf_counter() - t0) * 1000.0)

            lat_arr = np.asarray(latencies, dtype=np.float64)
            per_sample = lat_arr / bs

            results["batch_profiles"][f"batch_{bs}"] = {
                "batch_size": bs,
                "cold_start_ms": cold_ms,
                "batch_latency_mean_ms": round(float(np.mean(lat_arr)), 2),
                "per_sample_p50_ms": round(float(np.percentile(per_sample, 50)), 2),
                "per_sample_p95_ms": round(float(np.percentile(per_sample, 95)), 2),
                "per_sample_p99_ms": round(float(np.percentile(per_sample, 99)), 2) if num_runs >= 10 else round(float(np.max(per_sample)), 2),
                "throughput_fps": round(float(1000.0 / np.mean(per_sample)), 2),
            }

    return results
