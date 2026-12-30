# VISTA-VLM V8.1 Inference Performance Benchmarks

**CUDA Device:** `NVIDIA GeForce RTX 2050` (4.0 GB VRAM) | **Batch Size:** 1 | **Warmup/Measured:** 50/200 (CUDA), 5/20 (CPU)

| Workload | Device | Precision | P50 (ms) | P95 (ms) | P99 (ms) | FPS | Peak VRAM (MB) |
|---|---|---|---:|---:|---:|---:|---:|
| Track A `VISTA-Memory` (4k 3-NN) | CUDA | FP16 | 60.41 | 128.00 | 128.47 | 14.03 | 149.8 |
| Track A + Adaptive ROI (1-crop worst) | CUDA | FP16 | 259.35 | 305.74 | 333.20 | 3.74 | 153.8 |
| Track B `VISTA-Full` V8.1 (FPN+FiLM) | CUDA | AMP-FP16 | 304.34 | 402.20 | 449.32 | 2.24 | 252.2 |
| Track B `VISTA-Full` V8.1 (FPN+FiLM) | CUDA | FP32 | 825.55 | 950.20 | 972.72 | 1.21 | 246.8 |
| `VISTATinyStudent` (176,162 params) | CUDA | FP16 | 23.98 | 81.20 | 89.24 | 27.63 | 206.3 |
| Track A `VISTA-Memory` (4k 3-NN) | CPU | FP32 | 586.93 | 649.74 | 661.58 | 1.73 | - |
| `VISTATinyStudent` | CPU | FP32 | 46.04 | 52.76 | 59.14 | 21.25 | - |

![RTX 2050 Latency](../experiments/v8_1/figures/v8_1_rtx2050_latency.png)
