# VISTA-VLM V7.3 — Inference Performance & Profiling Report

**Date:** 2026-12-29  
**Source Artifact:** `experiments/v7_3/inference_profile.json`  
**Model Evaluated:** Authentic pretrained `facebook/dinov2-small` (`ed25f3a31f`, SHA-256 `ae1e99fcefd5...`), `518 × 518`, `batch_size = 1`, `M = 1,500` nominal memory bank prototypes.  
**Gate E Target:** Warm P95 latency `< 100.0 ms` on qualified target hardware.  
**Gate E Status (Measured Hardware):** **`FAIL`** on CPU (`786.14 ms` warm P95; GPU/ONNX/TensorRT **`NOT RUN`**).

---

## 1. Hardware & Runtime Environment

| Field | Measured Value |
|---|---|
| Host OS | `Windows-11-10.0.26300-SP0` |
| CPU | `Intel64 Family 6 Model 154 Stepping 3, GenuineIntel` (`12` logical cores) |
| PyTorch Default Threads | `8` |
| Python / PyTorch | `3.14.3` / `2.15.0+cpu` |
| System RAM (Total / Free snapshot) | `15.65 GB` / `2.58 GB` |
| Physical GPU Present | `NVIDIA GeForce RTX 2050` (`4,096 MiB` VRAM, Driver `610.91`) |
| CUDA Available in Active PyTorch | `False` (CPU-only wheel installed for Python 3.14) |
| ONNX / TensorRT | Not installed (`NOT RUN`) |

---

## 2. Device Qualification Summary

| Device / Runtime | P50 (ms) | P95 (ms) | FPS | Peak / Snapshot Memory | Status |
|---|---:|---:|---:|---:|---|
| **CPU — V7.3 Pretrained SDPA (8 threads)** | **717.61** | **786.14** | **1.38** | `626.04 MB` RSS | **Measured (`FAIL <100 ms`)** |
| CPU — V7.3 Pretrained Eager (8 threads) | 1,165.65 | 1,373.66 | 0.86 | `723.12 MB` RSS | Baseline (not retained) |
| CPU — V7.3 Dynamic INT8 Linear | 671.54 | 788.93 | 1.46 | `805.40 MB` RSS | Rejected (see §4) |
| CPU — V7.2 Random Stub SDPA (historical) | 876.03 | 914.08 | 1.16 | unrecorded | Historical (`experiments/v7_2/`) |
| Local NVIDIA GPU (RTX 2050 4 GB) | `NOT RUN` | `NOT RUN` | `NOT RUN` | `NOT RUN` | CPU-only PyTorch installed |
| ONNX Runtime | `NOT RUN` | `NOT RUN` | `NOT RUN` | `NOT RUN` | `onnx` / `onnxruntime` absent |
| TensorRT | `NOT RUN` | `NOT RUN` | `NOT RUN` | `NOT RUN` | `tensorrt` absent |

---

## 3. Component-Level Attribution (Batch Size 1, `518 × 518`, Pretrained SDPA)

From `profile_components()` (`warmup=3`, `runs=10`, separate pass from variant comparison; `cpu_percent_snapshot = 92.9%`, `process_rss_mb = 622.11 MB`):

| Stage | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Share of E2E |
|---|---:|---:|---:|---:|---:|
| Preprocessing (PNG decode + resize + norm) | `23.11` | `23.20` | `26.24` | — | _(outside forward)_ |
| **Backbone (`facebook/dinov2-small`)** | `670.09` | `680.50` | `714.90` | `725.99` | **84.2%** |
| Memory Bank Search (`1500 × 768`, k=3) | `24.44` | `24.58` | `26.05` | `26.25` | 3.1% |
| Global-Local FiLM Fusion | `13.31` | `13.19` | `15.21` | `15.38` | 1.7% |
| Progressive SE Decoder | `66.66` | `66.46` | `72.42` | `72.66` | 8.4% |
| Scoring & Anomaly Map | `5.79` | `6.16` | `6.85` | `6.95` | 0.7% |
| **End-to-End Forward Pass** | `795.86` | `769.26` | `909.45` | `959.60` | **100%** (`1.26 FPS`) |
| Cold-start first forward | `976.35` | — | — | — | — |

The authentic pretrained DINOv2 ViT-S/14 backbone consumes **84.2%** of single-image CPU inference time, confirming that achieving `< 100 ms` P95 at full `518 × 518` resolution requires GPU/TensorRT or compiled accelerator execution rather than micro-optimizing fusion or memory lookup.

---

## 4. Controlled Optimization Decisions & Accuracy Parity

| Optimization | P50 vs Baseline | P95 vs Baseline | Max Score Diff | Max Map Diff | Cosine Sim | Decision |
|---|---:|---:|---:|---:|---:|:---:|
| **SDPA vs Eager (`facebook/dinov2-small`)** | **-38.44%** | **-42.77%** | `3.0e-8` | `3.6e-7` | `1.000001` | **RETAINED** |
| CPU Dynamic INT8 Linear (`torch.ao.quantization`) | -6.43% vs SDPA | +0.35% vs SDPA | `0.02714` | `0.04695` | `0.999543` | **REJECTED** |

Why dynamic INT8 was rejected:
1. No P95 latency improvement (`788.93 ms` vs `786.14 ms`).
2. Process RSS increased by `+179 MB` (`805.40 MB` vs `626.04 MB`).
3. Introduced non-trivial score drift (`max_image_score_diff = 0.0271`, `max_anomaly_map_diff = 0.0469`).
4. Uses deprecated `torch.ao.quantization.quantize_dynamic` API (PyTorch recommends migrating to `torchao`).

---

## 5. CPU Thread-Count Sweep (`v7_3_pretrained_sdpa`)

| Threads | Cold Start (ms) | P50 (ms) | P95 (ms) | Mean (ms) | FPS | RSS (MB) |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1,056.05 | 1,107.45 | 1,186.55 | 1,116.79 | 0.90 | 635.93 |
| 6 | 819.69 | 818.46 | 1,045.93 | 880.48 | 1.14 | 641.12 |
| 8 | 856.83 | 810.16 | 899.89 | 824.42 | 1.21 | 640.02 |
| 12 | 875.01 | 786.09 | 838.24 | 788.34 | 1.27 | 661.29 |

All thread sweeps remain ~8–12× above the 100 ms target on CPU. Note that no resolution reduction or component removal was used to artificially lower latency.

---

## 6. Path to Sub-100-ms Qualification (Gate E)

To benchmark Gate E honestly on the host's physical **NVIDIA GeForce RTX 2050 (4 GB VRAM)** without modifying the model architecture:
1. Use a Python 3.11/3.12 virtual environment with an official CUDA-enabled PyTorch wheel.
2. Run `python scripts/profile_inference_v7_3.py` (supports CUDA synchronization, peak VRAM reporting, and FP16 evaluation) with `batch_size=1` and frozen pretrained backbone.
3. Evaluate ONNX Runtime (`CUDAExecutionProvider` / `OpenVINOExecutionProvider`) and TensorRT FP16 on actual hardware before claiming `< 100 ms` P95.
