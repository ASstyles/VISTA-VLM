# VISTA-VLM V8.2 End-to-End Inference Performance (`NVIDIA GeForce RTX 2050`)

| Workload | Cold (ms) | P50 (ms) | P95 (ms) | P99 (ms) | FPS | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `track_a_global_fp16_gemm` | 362.97 | 128.09 | 128.40 | 128.75 | 9.94 | 139.3 |
| `track_a_guided_filter` | 157.23 | 149.95 | 158.67 | 164.09 | 6.61 | 139.3 |
| `track_a_adaptive_roi2_1crop` | 274.49 | 343.83 | 388.26 | 389.96 | 2.95 | 145.6 |
| `track_a_adaptive_roi2_2crop_batched` | 561.78 | 616.92 | 649.15 | 664.42 | 1.62 | 193.4 |
| `track_b_vista_full_v8_2_fp16` | 620.53 | 349.20 | 351.66 | 352.06 | 2.86 | 212.8 |
| `track_d_edge_mobilenet_v3_small_256_fp32` | 138.67 | 11.08 | 17.95 | 23.83 | 85.04 | 25.2 |
| `track_d_edge_mobilenet_v3_small_256_fp16` | 113.28 | 12.26 | 20.68 | 25.81 | 73.17 | 24.5 |
| `track_d_edge_resnet18_256_fp32` | 45.62 | 20.11 | 39.12 | 39.24 | 43.89 | 54.3 |
| `track_d_edge_resnet18_256_fp16` | 47.66 | 31.57 | 31.91 | 32.24 | 36.23 | 54.0 |

![Latency Profile](../experiments/v8_2/figures/v8_2_rtx2050_latency.png)
