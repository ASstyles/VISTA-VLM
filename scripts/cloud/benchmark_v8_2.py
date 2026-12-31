#!/usr/bin/env python3
"""VISTA-VLM V8.2 Cross-Platform End-to-End Inference Benchmark."""
from __future__ import annotations

import argparse
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from vista_vlm.cloud.runtime import detect_runtime_environment, write_json_atomic
from vista_vlm.models.edge_v8_2 import VISTAEdgeSTFPM


def _sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark V8.2 edge & cloud runtime latency.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    env = detect_runtime_environment()
    results = {"schema_version": "8.2.0", "device": device, "environment": env, "models": {}}

    for bb in ("mobilenet_v3_small", "resnet18"):
        m = VISTAEdgeSTFPM(backbone=bb, pretrained_teacher=True, pretrained_student=False).to(device).eval()
        x = torch.randn(1, 3, 256, 256, device=device)
        with torch.inference_mode():
            for _ in range(args.warmup):
                _ = m(x)
            _sync(device)
            ts = []
            for _ in range(args.runs):
                _sync(device)
                t0 = time.perf_counter()
                _ = m(x)
                _sync(device)
                ts.append((time.perf_counter() - t0) * 1000.0)
        arr = np.asarray(ts)
        results["models"][f"vista_edge_stfpm_{bb}_256"] = {
            "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "p99_ms": round(float(np.percentile(arr, 99)), 2),
            "mean_ms": round(float(np.mean(arr)), 2),
            "fps": round(1000.0 / max(1e-6, float(np.mean(arr))), 2),
        }
        print(f"  {bb:20s}: p50={results['models'][f'vista_edge_stfpm_{bb}_256']['p50_ms']}ms p95={results['models'][f'vista_edge_stfpm_{bb}_256']['p95_ms']}ms fps={results['models'][f'vista_edge_stfpm_{bb}_256']['fps']}")

    if args.output:
        write_json_atomic(args.output, results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
