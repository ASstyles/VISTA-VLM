# VISTA-VLM V7.2 — Inference Performance Profiling & Optimization Report

**Date:** 2026-12-29  
**Source Data:** [`experiments/v7_2/inference_profile.json`](../experiments/v7_2/inference_profile.json)  
**Target:** P50 < 100 ms, P95 < 100 ms (on qualified target deployment hardware)  
**Gate E Status (CPU Host):** `FAIL` (honestly reported; CPU host cannot meet 100 ms for ViT-S/14 @ 518×518 without hardware acceleration)

---

## 1. Test Environment & Hardware Specification

| Field | Value |
|---|---|
| Platform | `Windows-11-10.0.26300-SP0` |
| CPU | `Intel64 Family 6 Model 154 Stepping 3, GenuineIntel` (12 logical threads) |
| PyTorch Default Threads | `8` |
| GPU / CUDA | **Unavailable** (`cuda_available = false`) |
| Python / PyTorch | `3.14.3` / `2.15.0+cpu` |
| Input Resolution | `518 × 518 × 3` (patch grid `37 × 37 = 1,369` tokens + CLS = `1,370`) |
| Batch Size | `1` (single-image latency; NOT batched throughput) |
| Memory Bank Size | `1,500` patches × `768` dims (`k = 3`) |
| Warmup / Measured Runs | `3` warmup / `10` measured runs |

---

## 2. Per-Component Latency Breakdown (V7.2 SDPA, `batch_size=1`, CPU)

| Component | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Min (ms) | Max (ms) | Share of E2E |
|---|---:|---:|---:|---:|---:|---:|---:|
| **DINOv2 ViT-S/14 Backbone** | 634.20 | **598.91** | 783.15 | 800.48 | 564.20 | 804.81 | **~79.7%** |
| **Progressive Segmentation Decoder** | 79.46 | 81.92 | 86.41 | 87.11 | 70.86 | 87.29 | ~10.0% |
| **Nominal Memory Bank Search (`cdist`)** | 29.12 | 28.58 | 37.06 | 37.15 | 23.14 | 37.17 | ~3.7% |
| **Global-Local FiLM Fusion** | 16.56 | 16.35 | 21.26 | 22.72 | 13.10 | 23.08 | ~2.1% |
| **Unified Scoring & Map Fusion** | 6.37 | 6.31 | 8.89 | 9.36 | 4.60 | 9.48 | ~0.8% |
| **End-to-End Forward (Cold Start)** | — | 745.03 | — | — | — | — | — |
| **End-to-End Forward (Warm)** | **796.21** | **786.51** | **880.38** | **904.45** | 721.72 | 910.46 | **100%** |

**Warm Single-Image Throughput:** `1.26 FPS`

---

## 3. Controlled Optimization Experiments (Measured, Not Guessed)

| Variant | P50 (ms) | P95 (ms) | Speedup vs Baseline | Accuracy / Parity | Decision |
|---|---:|---:|---:|---|:---:|
| **V7.1 Baseline (manual `QK^T` attention, 8 threads)** | 982.75 | 1,115.21 | — | Reference | Replaced |
| **V7.2 `F.scaled_dot_product_attention` (8 threads, FP32)** | **876.03** | **914.08** | **−10.86%** (`−18.0%` P95) | `max_score_diff=0.0`, `max_map_diff=2.1e-7`, `cos=1.00000` | **RETAINED** |
| **`torch.inference_mode()` at inference boundaries** | Included | Included | Zero overhead vs `no_grad()` | Exact parity | **RETAINED** |
| **Manual BLAS `||a||² + ||b||² - 2ab` vs `torch.cdist`** | 23.91 vs 23.66 | 30.86 vs 25.15 | **No gain** | `max_diff=0.0` | **REJECTED** |
| **CPU `bfloat16` autocast (no AVX-512 BF16)** | 4,372.06 (backbone) | 4,635.11 | **7.3× SLOWER** | `cls_cos=0.99998` | **REJECTED** |
| **Dynamic INT8 Linear Quantization (backbone micro-bench)** | 491.20 (backbone) | 508.41 | −31.8% vs 720 ms manual | `cls_cos=0.99826` | **Opt-in only** (deprecated `torch.ao.quantization` API in PyTorch 2.15) |

### CPU Thread Sweep (V7.2 SDPA, End-to-End `batch_size=1`)

| Threads | Cold Start (ms) | P50 (ms) | P95 (ms) | Mean (ms) | FPS |
|---:|---:|---:|---:|---:|---:|
| 4 | 989.99 | 987.83 | 1,221.91 | 1,024.86 | 0.98 |
| 6 | 953.15 | 1,031.63 | 1,134.61 | 1,014.56 | 0.99 |
| **8 (default)** | **870.17** | **932.27** | **979.99** | **920.32** | **1.09** |
| 12 | 995.65 | 972.71 | 1,092.90 | 972.30 | 1.03 |

*Note: Windows CPU frequency scaling introduces run-to-run variance across sequential sweeps; default `threads=8` consistently delivered the lowest P50 and P95 latency.*

---

## 4. Honest Hardware Assessment for `< 100 ms` Pilot Target

The DINOv2 ViT-S/14 backbone at **518×518 (`1,370` tokens)** accounts for **~80%** of total inference time on CPU because self-attention scales quadratically with token count. In accordance with V7.2 non-negotiable rules, image resolution (`518×518`), model branches, and localization fidelity were **NOT** silently reduced to pass a latency number.

### Recommended Target Deployment Hardware to Achieve `< 100 ms` P95
1. **NVIDIA Discrete/Server GPU (T4 / L4 / RTX 4060+ / A10G)** with FP16 / `torch.compile` / TensorRT export (expected 10–30 ms E2E for ViT-S/14 @ 518×518 — **must be benchmarked on real hardware before marking Gate E PASS**).
2. **Edge GPU (Jetson Orin NX / AGX Orin)** with TensorRT FP16.
3. **Intel OpenVINO / ONNX Runtime INT8** if CPU-only industrial PC deployment is required (benchmark required before claiming compliance).

## 5. Reproduction Command

```bash
python scripts/profile_inference.py
```
