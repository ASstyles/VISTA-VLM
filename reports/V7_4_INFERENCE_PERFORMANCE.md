# VISTA-VLM V7.4 — CPU & RTX 2050 GPU Inference Performance Report

Sources: `experiments/v7_4/inference_profile_cuda.json` (RTX 2050, `torch 2.6.0+cu124`, Python `3.12.16`) and `experiments/v7_4/inference_profile_cpu.json` (Intel 12-thread CPU, `torch 2.15.0+cpu`, Python `3.14.3`).

## 1. End-to-End Batch-1 `518×518` Benchmark Summary

| Device / Variant | Warmup / Runs | Cold Start | P50 (ms) | P95 (ms) | P99 (ms) | FPS | Peak VRAM / RSS | Cosine vs FP32 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **GPU RTX 2050** `eager_fp32` | 20 / 50 | 450.56 | 829.15 | 859.17 | 867.90 | 1.21 | 335.86 MB VRAM | `1.000000` |
| **GPU RTX 2050** `sdpa_fp32` | 50 / 200 | 129.03 | 415.97 | 615.31 | 644.01 | 2.22 | **173.21 MB** VRAM | `1.000000` |
| **GPU RTX 2050** **`sdpa_fp16_autocast`** *(best)* | 50 / 200 | 475.87 | **237.02** | **249.66** | 266.37 | **4.32** | 186.02 MB VRAM | **`1.000000`** |
| **GPU RTX 2050** `sdpa_fp16_channels_last` | 50 / 200 | 227.72 | 237.99 | 267.46 | 268.73 | 4.15 | 194.86 MB VRAM | `1.000000` |
| **CPU** `eager_fp32` | 5 / 15 | 807.56 | 810.50 | 839.91 | 855.08 | 1.23 | 738.23 MB RSS | `1.000001` |
| **CPU** **`sdpa_fp32`** *(best CPU)* | 5 / 15 | 612.71 | **630.60** | **663.88** | 698.49 | **1.58** | **627.45 MB** RSS | `1.000001` |

- **GPU Optimization Gain:** `sdpa_fp16_autocast` achieves **`3.50×`** P50 speedup over `eager_fp32` with `max_score_diff = 7.3e-5`, `max_map_diff = 5.71e-4`, `cos = 1.000000`, and only **`186.02 MB` peak VRAM** (4.5% of the RTX 2050's 4 GB budget).
- **CPU Optimization Gain vs V7.3:** P50 improved `717.61 → 630.60 ms` (`-12.1%`), P95 improved `786.14 → 663.88 ms` (`-15.6%`).
- **Thermal-throttle observation (RTX 2050, 30W TGP):** Initial 30-run component profile recorded faster burst clocks: backbone `64.38 ms` P50, memory search `3.50 ms`, fusion `1.65 ms`, decoder `6.49 ms`, scoring `1.19 ms` (`end_to_end` P50 `97.13 ms`, min `77.03 ms`). Under sustained 200-iteration load, laptop thermal throttling pushed steady-state `sdpa_fp16_autocast` P95 to `249.66 ms`.
- **Preprocessing (decode + resize + norm):** `16.74 ms` P50 GPU run / `15.93 ms` P50 CPU run.
- **Optional pretrained CLIP ROI verification (cached text):** `222.61 ms` P50 (CUDA) / `187.52 ms` P50 (CPU).
- **ONNX Runtime / TensorRT:** `NOT_RUN` (packages not installed locally).

## 2. Gate E Verdict

**`FAIL`** — sustained 200-iteration P95 on the 30W laptop RTX 2050 is `249.66 ms >= 100.0 ms` (CPU `663.88 ms`). Qualified desktop/server GPUs (e.g., RTX 3060/4060, T4, L4, or Jetson Orin AGX with sustained 60–150W TDP) are required to clear `<100 ms` P95 reliably.
