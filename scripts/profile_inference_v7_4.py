#!/usr/bin/env python3
"""
VISTA-VLM V7.4 Comprehensive CPU / GPU Inference Performance Profiler.
======================================================================
Profiles the COMPLETE batch_size=1, 518x518 pipeline:
  - Image decode, resize, normalize
  - DINOv2 ViT-S/14 backbone (eager vs SDPA vs FP16 autocast vs channels_last)
  - Nominal memory-bank search
  - Global-local fusion
  - Progressive segmentation decoder
  - Unified anomaly scoring & map generation
  - Optional pretrained CLIP ViT-B/16 ROI verification
Checks numerical parity (max abs error & cosine similarity vs FP32 reference)
and records peak VRAM (on CUDA), RSS RAM, cold-start, P50/P95/P99/mean/std/FPS.
"""

from __future__ import annotations

import argparse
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
from vista_vlm.models.backbones.clip_vision import PretrainedCLIPModel
from vista_vlm.models.vista_model import VISTAAnomalyModel
from vista_vlm.optimization.benchmark import get_hardware_summary, profile_components


def _sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _stats(samples_ms: List[float]) -> Dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 2),
        "std_ms": round(float(np.std(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "min_ms": round(float(np.min(arr)), 2),
        "max_ms": round(float(np.max(arr)), 2),
        "fps": round(1000.0 / max(1e-6, float(np.mean(arr))), 2),
    }


def _parity(ref: Dict[str, Any], cand: Dict[str, Any]) -> Dict[str, float]:
    s_diff = float((ref["image_score"].float() - cand["image_score"].float()).abs().max().item())
    m_diff = float((ref["anomaly_map"].float() - cand["anomaly_map"].float()).abs().max().item())
    m_cos = float(
        F.cosine_similarity(
            ref["anomaly_map"].float().reshape(1, -1),
            cand["anomaly_map"].float().reshape(1, -1),
        ).item()
    )
    return {
        "max_image_score_diff": round(s_diff, 6),
        "max_anomaly_map_diff": round(m_diff, 6),
        "anomaly_map_cosine_similarity": round(m_cos, 6),
    }


def _bench_variant(
    model: VISTAAnomalyModel,
    x: torch.Tensor,
    device: str,
    *,
    warmup: int,
    runs: int,
    use_fp16: bool = False,
    channels_last: bool = False,
) -> Dict[str, Any]:
    x_in = x.to(memory_format=torch.channels_last) if channels_last else x
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    def _run_once():
        if use_fp16 and device.startswith("cuda"):
            with torch.amp.autocast("cuda", dtype=torch.float16):
                return model(x_in)
        return model(x_in)

    with torch.inference_mode():
        _sync(device)
        t_cold = time.perf_counter()
        out = _run_once()
        _sync(device)
        cold_ms = round((time.perf_counter() - t_cold) * 1000.0, 2)

        for _ in range(max(0, warmup - 1)):
            out = _run_once()
        _sync(device)

        ts: List[float] = []
        for _ in range(runs):
            _sync(device)
            t0 = time.perf_counter()
            out = _run_once()
            _sync(device)
            ts.append((time.perf_counter() - t0) * 1000.0)

    res: Dict[str, Any] = {
        "cold_start_ms": cold_ms,
        **_stats(ts),
        "warmup_iters": warmup,
        "measured_iters": runs,
        "_out": out,
    }
    if device.startswith("cuda") and torch.cuda.is_available():
        res["peak_vram_allocated_mb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
        res["peak_vram_reserved_mb"] = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 2)
    try:
        import psutil
        res["process_rss_mb"] = round(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2), 2)
    except Exception:
        pass
    return res


def _bench_preproc(size: int = 518, runs: int = 50) -> Dict[str, float]:
    buf = io.BytesIO()
    Image.fromarray((np.random.RandomState(42).rand(600, 800, 3) * 255).astype(np.uint8)).save(buf, format="PNG")
    raw = buf.getvalue()
    tf = VISTATransform(image_size=size, is_training=False)
    for _ in range(5):
        _ = tf(Image.open(io.BytesIO(raw)).convert("RGB"))
    ts: List[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = tf(Image.open(io.BytesIO(raw)).convert("RGB"))
        ts.append((time.perf_counter() - t0) * 1000.0)
    return _stats(ts)


def _bench_clip(device: str, warmup: int = 5, runs: int = 20) -> Dict[str, Any]:
    clip = PretrainedCLIPModel(offline_only=True).to(device).eval()
    img = Image.fromarray((np.random.RandomState(42).rand(224, 224, 3) * 255).astype(np.uint8))
    prompts = ["a normal industrial part", "a scratched part", "a cracked part"]
    txt_f = clip.encode_text(prompts).to(device)
    pv = clip.preprocess_pil(img).to(device)

    with torch.inference_mode():
        for _ in range(warmup):
            _ = clip.compute_similarity(clip.encode_image(pv), txt_f)
        _sync(device)
        ts: List[float] = []
        for _ in range(runs):
            _sync(device)
            t0 = time.perf_counter()
            _ = clip.compute_similarity(clip.encode_image(pv), txt_f)
            _sync(device)
            ts.append((time.perf_counter() - t0) * 1000.0)
    return {"model_id": clip.model_id, "cached_text_embeddings": True, **_stats(ts)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--runs", type=int, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")

    warmup = args.warmup if args.warmup is not None else (50 if device == "cuda" else 5)
    runs = args.runs if args.runs is not None else (200 if device == "cuda" else 15)
    os.makedirs("experiments/v7_4", exist_ok=True)
    torch.manual_seed(42)

    print(f"Profiling VISTA-VLM V7.4 on device={device} (warmup={warmup}, runs={runs})...")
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
        "device": device,
        "hardware": get_hardware_summary(device),
        "backbone_provenance": model_sdpa.get_backbone_provenance(),
        "batch_size": 1,
        "input_resolution": "518x518",
        "preprocessing_decode_resize_norm": _bench_preproc(518, runs=30 if device == "cuda" else 15),
        "component_profile": profile_components(model_sdpa, input_size=518, num_warmup=min(10, warmup), num_runs=min(30, runs), device=device),
        "variants": {},
    }

    # 1. SDPA FP32
    r_sdpa = _bench_variant(model_sdpa, x, device, warmup=warmup, runs=runs)
    ref_out = r_sdpa.pop("_out")
    results["variants"]["sdpa_fp32"] = r_sdpa
    print(f"  sdpa_fp32: p50={r_sdpa['p50_ms']}ms p95={r_sdpa['p95_ms']}ms fps={r_sdpa['fps']}")

    # 2. Eager FP32 baseline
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
    r_eager = _bench_variant(model_eager, x, device, warmup=min(20, warmup), runs=min(50, runs))
    eager_out = r_eager.pop("_out")
    r_eager["parity_vs_sdpa_fp32"] = _parity(ref_out, eager_out)
    results["variants"]["eager_fp32"] = r_eager
    print(f"  eager_fp32: p50={r_eager['p50_ms']}ms p95={r_eager['p95_ms']}ms fps={r_eager['fps']}")
    del model_eager

    # 3. CUDA-specific optimizations: FP16 autocast + channels_last
    if device == "cuda":
        r_fp16 = _bench_variant(model_sdpa, x, device, warmup=warmup, runs=runs, use_fp16=True)
        fp16_out = r_fp16.pop("_out")
        r_fp16["parity_vs_sdpa_fp32"] = _parity(ref_out, fp16_out)
        results["variants"]["sdpa_fp16_autocast"] = r_fp16
        print(f"  sdpa_fp16_autocast: p50={r_fp16['p50_ms']}ms p95={r_fp16['p95_ms']}ms fps={r_fp16['fps']} vram={r_fp16.get('peak_vram_allocated_mb')}MB cos={r_fp16['parity_vs_sdpa_fp32']['anomaly_map_cosine_similarity']}")

        r_fp16_cl = _bench_variant(model_sdpa, x, device, warmup=warmup, runs=runs, use_fp16=True, channels_last=True)
        fp16_cl_out = r_fp16_cl.pop("_out")
        r_fp16_cl["parity_vs_sdpa_fp32"] = _parity(ref_out, fp16_cl_out)
        results["variants"]["sdpa_fp16_channels_last"] = r_fp16_cl
        print(f"  sdpa_fp16_channels_last: p50={r_fp16_cl['p50_ms']}ms p95={r_fp16_cl['p95_ms']}ms fps={r_fp16_cl['fps']} vram={r_fp16_cl.get('peak_vram_allocated_mb')}MB cos={r_fp16_cl['parity_vs_sdpa_fp32']['anomaly_map_cosine_similarity']}")

    # 4. Optional CLIP ROI verification latency
    try:
        results["optional_clip_roi_verification"] = _bench_clip(device, warmup=5, runs=20 if device == "cuda" else 8)
        print(f"  clip_roi_verification: p50={results['optional_clip_roi_verification']['p50_ms']}ms p95={results['optional_clip_roi_verification']['p95_ms']}ms")
    except Exception as exc:
        results["optional_clip_roi_verification"] = {"status": "UNAVAILABLE", "error": str(exc)}

    best_name, best_stats = min(results["variants"].items(), key=lambda kv: kv[1]["p95_ms"])
    results["summary"] = {
        "device": device,
        "best_variant": best_name,
        "best_p50_ms": best_stats["p50_ms"],
        "best_p95_ms": best_stats["p95_ms"],
        "best_fps": best_stats["fps"],
        "peak_vram_allocated_mb": best_stats.get("peak_vram_allocated_mb"),
        "meets_100ms_target": bool(best_stats["p95_ms"] < 100.0),
    }

    out_path = args.output or f"experiments/v7_4/inference_profile_{device}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved profile to {out_path}")
    print(json.dumps(results["summary"], indent=2))


if __name__ == "__main__":
    main()
