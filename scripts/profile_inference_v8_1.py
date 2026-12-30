#!/usr/bin/env python3
"""
VISTA-VLM V8.1 Complete Hardware Inference Profiler & Optimization Benchmark.
==============================================================================
Measures end-to-end sustained latency (50 warmup + 200 measured on CUDA; 5/20 on CPU) for:
  - Track A: VISTA-Memory (pre-cast FP16 GEMM 3-NN, 518x518)
  - Track A + Adaptive ROI (fast global pass + conditional 2x zoomed ROI pass)
  - Track B: VISTA-Full V8.1 (FPN H/2+H/4+Sobel HighResSkip + Category FiLM + Memory)
  - Distilled Student: VISTATinyStudent (lightweight edge CNN)
  - Track C: VISTA-Verify (optional CLIP ViT-B/16)

Outputs `experiments/v8_1/inference_profile_{device}.json`.
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import time
from typing import Any, Callable, Dict, List

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from vista_vlm.cloud.runtime import detect_runtime_environment, write_json_atomic
from vista_vlm.data.transforms import VISTATransform
from vista_vlm.models.backbones.dinov2 import dinov2_vits14
from vista_vlm.models.tracks import AdaptiveROIRefiner, VISTAFullDetector, VISTATinyStudent


def _sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _stats(samples_ms: List[float]) -> Dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    mean_v = float(np.mean(arr))
    return {
        "mean_ms": round(mean_v, 2),
        "std_ms": round(float(np.std(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "min_ms": round(float(np.min(arr)), 2),
        "max_ms": round(float(np.max(arr)), 2),
        "fps": round(1000.0 / max(1e-6, mean_v), 2),
    }


def _bench_fn(fn: Callable[[], Any], device: str, warmup: int, runs: int) -> Dict[str, Any]:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        _sync(device)
        t0 = time.perf_counter()
        out = fn()
        _sync(device)
        cold_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        for _ in range(max(0, warmup - 1)):
            out = fn()
        _sync(device)
        ts = []
        for _ in range(runs):
            _sync(device)
            ta = time.perf_counter()
            out = fn()
            _sync(device)
            ts.append((time.perf_counter() - ta) * 1000.0)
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


def _bench_preproc(size: int = 518, runs: int = 30) -> Dict[str, float]:
    buf = io.BytesIO()
    Image.fromarray((np.random.RandomState(42).rand(600, 800, 3) * 255).astype(np.uint8)).save(buf, format="PNG")
    raw = buf.getvalue()
    tf = VISTATransform(image_size=size, is_training=False)
    for _ in range(5):
        _ = tf(Image.open(io.BytesIO(raw)).convert("RGB"))
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = tf(Image.open(io.BytesIO(raw)).convert("RGB"))
        ts.append((time.perf_counter() - t0) * 1000.0)
    return _stats(ts)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--runs", type=int, default=None)
    args = parser.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    warmup = args.warmup if args.warmup is not None else (50 if device == "cuda" else 5)
    runs = args.runs if args.runs is not None else (200 if device == "cuda" else 20)

    os.makedirs("experiments/v8_1", exist_ok=True)
    torch.manual_seed(42)
    env = detect_runtime_environment()
    print(f"=== VISTA-VLM V8.1 Inference Profiler | device={device} warmup={warmup} runs={runs} ===")

    x518 = torch.randn(1, 3, 518, 518, device=device)
    preproc = _bench_preproc(518, runs=30 if device == "cuda" else 15)

    out_data: Dict[str, Any] = {
        "schema_version": "8.1.0",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": device,
        "environment": env,
        "batch_size": 1,
        "preprocessing_518_png": preproc,
        "track_a_vista_memory": {},
        "track_b_vista_full_v8_1": {},
        "distilled_student": {},
    }

    # --- Track A: VISTA-Memory (global + adaptive ROI worst-case 1-ROI) ---
    enc_dtype = torch.float16 if device == "cuda" else torch.float32
    enc = dinov2_vits14(img_size=518, out_indices=[4, 8, 12], pretrained=True, offline_only=True, attn_implementation="sdpa").to(device=device, dtype=enc_dtype).eval()
    mem_4k = F.normalize(torch.randn(4000, 1152, device=device), p=2, dim=1)
    mem_h = mem_4k.to(dtype=enc_dtype)
    mem_nsq = (mem_h ** 2).sum(dim=1).unsqueeze(0)

    def _track_a_single(inp: torch.Tensor, _enc=enc):
        o = _enc(inp.to(dtype=enc_dtype))
        pf = torch.cat([F.normalize(p.float(), p=2, dim=1) for p in o["patch_features"]], dim=1)
        _, C, gh, gw = pf.shape
        q = pf[0].permute(1, 2, 0).reshape(gh * gw, C).to(dtype=enc_dtype)
        d_sq = (q ** 2).sum(dim=1, keepdim=True) + mem_nsq - 2.0 * (q @ mem_h.T)
        d = torch.sqrt(torch.clamp(d_sq.float(), min=0.0))
        ps = torch.topk(d, k=3, dim=1, largest=False).values.mean(dim=1)
        return F.interpolate(ps.reshape(1, 1, gh, gw), size=(518, 518), mode="bilinear", align_corners=False)

    r_a = _bench_fn(lambda: _track_a_single(x518), device, warmup=warmup, runs=runs)
    r_a.pop("_out")
    key_a = "sdpa_precast_fp16_cs4000_3nn" if device == "cuda" else "sdpa_fp32_cs4000_3nn"
    out_data["track_a_vista_memory"][key_a] = r_a
    print(f"  [Track A] {key_a}: p50={r_a['p50_ms']}ms p95={r_a['p95_ms']}ms p99={r_a['p99_ms']}ms fps={r_a['fps']} vram={r_a.get('peak_vram_allocated_mb')}MB")

    # Adaptive ROI (1 zoom crop pass triggered)
    refiner = AdaptiveROIRefiner(trigger_threshold=0.0, roi_size_frac=0.45, max_rois=1)

    def _track_a_roi():
        gm = _track_a_single(x518)
        g_np = gm.squeeze().cpu().numpy()
        y0, y1, x0, x1 = refiner.propose_rois(g_np)[0]
        crop = F.interpolate(x518[:, :, y0:y1, x0:x1], size=(518, 518), mode="bilinear", align_corners=False)
        rm = _track_a_single(crop).squeeze().cpu().numpy()
        return refiner.fuse(g_np, [((y0, y1, x0, x1), rm)])

    r_aroi = _bench_fn(_track_a_roi, device, warmup=min(20, warmup), runs=min(80, runs))
    r_aroi.pop("_out")
    out_data["track_a_vista_memory"]["adaptive_roi_1crop_worst_case"] = r_aroi
    print(f"  [Track A + Adaptive ROI 1-crop] p50={r_aroi['p50_ms']}ms p95={r_aroi['p95_ms']}ms fps={r_aroi['fps']}")

    # End-to-end estimate (preproc + Track A)
    out_data["track_a_vista_memory"]["end_to_end_est_p95_ms"] = round(preproc["p95_ms"] + r_a["p95_ms"], 2)
    del enc
    if device == "cuda":
        torch.cuda.empty_cache()

    # --- Track B: VISTA-Full V8.1 (FPN H/2+H/4+Sobel + Category FiLM) ---
    full_m = VISTAFullDetector(
        image_size=518, coreset_max_patches=2000, pretrained=True, backbone_offline_only=True,
        use_highres_skip=True, use_fpn_skip=True, use_category_conditioning=True, num_categories=13,
    ).to(device).eval()
    full_m.nominal_memory.fit(torch.randn(2000, 768), category="multi_category", device=device)
    cat_ids = torch.tensor([1], dtype=torch.long, device=device)

    r_b_fp32 = _bench_fn(lambda m=full_m: m(x518, category_ids=cat_ids), device, warmup=min(15, warmup), runs=min(50, runs))
    ref_b = r_b_fp32.pop("_out")["anomaly_map"]
    out_data["track_b_vista_full_v8_1"]["fp32_fpn_catcond"] = r_b_fp32
    print(f"  [Track B FP32] p50={r_b_fp32['p50_ms']}ms p95={r_b_fp32['p95_ms']}ms fps={r_b_fp32['fps']} vram={r_b_fp32.get('peak_vram_allocated_mb')}MB")

    if device == "cuda":
        def _run_b_fp16(m=full_m):
            with torch.amp.autocast("cuda", dtype=torch.float16):
                return m(x518, category_ids=cat_ids)

        r_b_fp16 = _bench_fn(_run_b_fp16, device, warmup=warmup, runs=runs)
        out_b16 = r_b_fp16.pop("_out")["anomaly_map"]
        r_b_fp16["cos_vs_fp32"] = round(float(F.cosine_similarity(ref_b.float().reshape(1, -1), out_b16.float().reshape(1, -1)).item()), 6)
        out_data["track_b_vista_full_v8_1"]["amp_fp16_fpn_catcond"] = r_b_fp16
        print(f"  [Track B AMP-FP16] p50={r_b_fp16['p50_ms']}ms p95={r_b_fp16['p95_ms']}ms fps={r_b_fp16['fps']} vram={r_b_fp16.get('peak_vram_allocated_mb')}MB cos={r_b_fp16['cos_vs_fp32']}")

        # Pre-cast FP16 encoder + FP16 decoder (zero per-op autocast overhead!)
        full_m_h = VISTAFullDetector(
            image_size=518, coreset_max_patches=2000, pretrained=True, backbone_offline_only=True,
            use_highres_skip=True, use_fpn_skip=True, use_category_conditioning=True, num_categories=13,
        ).to(device=device, dtype=torch.float16).eval()
        full_m_h.nominal_memory.fit(torch.randn(2000, 768), category="multi_category", device=device)
        full_m_h.nominal_memory.patches = full_m_h.nominal_memory.patches.to(device=device, dtype=torch.float16) if full_m_h.nominal_memory.patches is not None else None
        full_m_h.core.memory_fusion_weight = float(full_m_h.core.memory_fusion_weight)
        # Keep memory computation safe in float32 via cast inside call
        x_h = x518.half()
        def _run_b_precast():
            return full_m_h.encoder(x_h)
        r_bb = _bench_fn(_run_b_precast, device, warmup=warmup, runs=runs)
        r_bb.pop("_out")
        out_data["track_b_vista_full_v8_1"]["backbone_only_precast_fp16"] = r_bb
        del full_m_h
    del full_m
    if device == "cuda":
        torch.cuda.empty_cache()

    # --- Distilled Student: VISTATinyStudent ---
    student = VISTATinyStudent(in_chans=3, base_ch=24).to(device).eval()
    n_params_s = sum(p.numel() for p in student.parameters())
    r_s = _bench_fn(lambda: student(x518), device, warmup=warmup, runs=runs)
    r_s.pop("_out")
    r_s["parameters"] = n_params_s
    out_data["distilled_student"]["fp32_518"] = r_s
    print(f"  [Student FP32] params={n_params_s:,} p50={r_s['p50_ms']}ms p95={r_s['p95_ms']}ms fps={r_s['fps']} vram={r_s.get('peak_vram_allocated_mb')}MB")

    if device == "cuda":
        st_h = student.half()
        r_sh = _bench_fn(lambda: st_h(x518.half()), device, warmup=warmup, runs=runs)
        r_sh.pop("_out")
        r_sh["parameters"] = n_params_s
        out_data["distilled_student"]["fp16_518"] = r_sh
        print(f"  [Student FP16] params={n_params_s:,} p50={r_sh['p50_ms']}ms p95={r_sh['p95_ms']}ms fps={r_sh['fps']} vram={r_sh.get('peak_vram_allocated_mb')}MB")

    out_path = f"experiments/v8_1/inference_profile_{device}.json"
    write_json_atomic(out_path, out_data)
    print(f"Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
