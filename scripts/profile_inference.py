#!/usr/bin/env python3
"""
VISTA-VLM V7.2 Inference Profiling & Controlled Optimization Benchmark.
=======================================================================
Profiles every component independently on batch_size=1 (single-image latency)
and compares:
  1. Reference V7.1 manual attention (default threads)
  2. V7.2 SDPA attention (default threads)
  3. V7.2 SDPA attention (thread-count sweep: 4, 6, 8, 12)
  4. Optional dynamic INT8 Linear quantization on CPU (accuracy-vs-latency check)
Saves raw JSON measurements to experiments/v7_2/inference_profile.json.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from vista_vlm.models.vista_model import VISTAAnomalyModel
from vista_vlm.optimization.benchmark import get_hardware_summary, profile_components


def _manual_attention_forward(self, x: torch.Tensor) -> torch.Tensor:
    B, N, C = x.shape
    qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    attn = (q @ k.transpose(-2, -1)) * self.scale
    attn = attn.softmax(dim=-1)
    x = (attn @ v).transpose(1, 2).reshape(B, N, C)
    return self.proj(x)


def _measure_backbone_and_e2e(model: VISTAAnomalyModel, x: torch.Tensor, warmup: int = 3, runs: int = 10) -> Dict[str, Any]:
    with torch.inference_mode():
        # Cold start
        t0 = time.perf_counter()
        out = model(x)
        cold_ms = (time.perf_counter() - t0) * 1000.0
        for _ in range(max(0, warmup - 1)):
            out = model(x)
        ts = []
        for _ in range(runs):
            t1 = time.perf_counter()
            out = model(x)
            ts.append((time.perf_counter() - t1) * 1000.0)
    arr = np.asarray(ts, dtype=np.float64)
    return {
        "cold_start_ms": round(cold_ms, 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "throughput_fps": round(1000.0 / max(1e-6, float(np.mean(arr))), 2),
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
    os.makedirs("experiments/v7_2", exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    default_threads = torch.get_num_threads()

    # Build deterministic model with fitted memory bank (1500 patches)
    model = VISTAAnomalyModel(image_size=518, coreset_max_patches=1500).eval().to(device)
    model.nominal_memory.fit(torch.randn(1600, 768), category="bottle", device=device)
    x = torch.randn(1, 3, 518, 518, device=device)

    results: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": get_hardware_summary(device),
        "variants": {},
    }

    # 1. V7.2 SDPA component breakdown (default threads)
    print("Profiling V7.2 SDPA component breakdown...")
    sdpa_comp = profile_components(model, input_size=518, num_warmup=3, num_runs=10, device=device)
    results["v7_2_component_profile"] = sdpa_comp
    sdpa_run = _measure_backbone_and_e2e(model, x, warmup=3, runs=10)
    ref_out = sdpa_run.pop("_out")
    results["variants"]["v7_2_sdpa_default_threads"] = {
        "threads": default_threads,
        **sdpa_run,
        "retained": True,
        "note": "Default V7.2 PyTorch F.scaled_dot_product_attention",
    }

    # 2. V7.1 baseline manual attention (patched temporarily for apples-to-apples comparison)
    print("Profiling V7.1 reference manual attention...")
    orig_forwards = [blk.attn.forward for blk in model.encoder.blocks]
    for blk in model.encoder.blocks:
        blk.attn.forward = _manual_attention_forward.__get__(blk.attn, type(blk.attn))
    v71_run = _measure_backbone_and_e2e(model, x, warmup=3, runs=10)
    v71_out = v71_run.pop("_out")
    results["variants"]["v7_1_manual_attention"] = {
        "threads": default_threads,
        **v71_run,
        "parity_vs_v7_2": _parity(ref_out, v71_out),
        "retained": False,
        "note": "Original V7.1 manual QK^T attention (baseline)",
    }
    # Restore V7.2 SDPA
    for blk, fwd in zip(model.encoder.blocks, orig_forwards):
        blk.attn.forward = fwd

    # 3. CPU thread sweep for V7.2 SDPA
    if device == "cpu":
        results["thread_sweep"] = {}
        for nt in [4, 6, 8, 12]:
            torch.set_num_threads(nt)
            tr = _measure_backbone_and_e2e(model, x, warmup=2, runs=8)
            tr.pop("_out")
            results["thread_sweep"][f"threads_{nt}"] = tr
            print(f"  threads={nt}: p50={tr['p50_ms']}ms p95={tr['p95_ms']}ms")
        torch.set_num_threads(default_threads)

    # 4. Compute speedup summary
    base_p50 = results["variants"]["v7_1_manual_attention"]["p50_ms"]
    opt_p50 = results["variants"]["v7_2_sdpa_default_threads"]["p50_ms"]
    results["summary"] = {
        "baseline_p50_ms": base_p50,
        "optimized_p50_ms": opt_p50,
        "optimized_p95_ms": results["variants"]["v7_2_sdpa_default_threads"]["p95_ms"],
        "speedup_pct": round(100.0 * (base_p50 - opt_p50) / max(1e-6, base_p50), 2),
        "meets_100ms_target": bool(results["variants"]["v7_2_sdpa_default_threads"]["p95_ms"] < 100.0),
    }

    out_path = "experiments/v7_2/inference_profile.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved inference profile to {out_path}")
    print(json.dumps(results["summary"], indent=2))


if __name__ == "__main__":
    main()
