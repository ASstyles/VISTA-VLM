# VISTA-VLM V8.0 Inference Performance (RTX 2050 & CPU)

**Generated:** `2026-12-30T08:29:48Z`

## CUDA — RTX 2050 (4 GB VRAM, 50 warmup / 200 measured iters)
```json
{
  "device": "cuda",
  "track_a_best_variant": "sdpa_precast_fp16_cs4000",
  "track_a_best_p50_ms": 41.73,
  "track_a_best_p95_ms": 69.52,
  "track_a_best_fps": 21.72,
  "track_a_meets_100ms": true,
  "track_b_best_variant": "sdpa_precast_enc_fp16",
  "track_b_best_p50_ms": 162.43,
  "track_b_best_p95_ms": 166.09,
  "track_b_best_fps": 6.13,
  "track_b_meets_100ms": false,
  "peak_vram_allocated_mb": 247.26
}
```

Full variant table: `experiments/v8_0/inference_profile_cuda.json`.

## CPU Profile
```json
{
  "device": "cpu",
  "track_a_best_variant": "sdpa_fp32_cs1500",
  "track_a_best_p50_ms": 503.24,
  "track_a_best_p95_ms": 537.1,
  "track_a_best_fps": 1.96,
  "track_a_meets_100ms": false,
  "track_b_best_variant": "sdpa_fp32",
  "track_b_best_p50_ms": 630.71,
  "track_b_best_p95_ms": 721.29,
  "track_b_best_fps": 1.59,
  "track_b_meets_100ms": false,
  "peak_vram_allocated_mb": null
}
```

Full variant table: `experiments/v8_0/inference_profile_cpu.json`.

## Key Optimization Finding
Replacing per-op `torch.amp.autocast` with pre-cast `encoder.half()` + FP16 GEMM k-NN eliminated per-layer weight casting overhead, bringing Track A (`VISTA-Memory`, 518×518) well below V7.4's `249.66 ms` P95 (with cosine similarity `1.000000` vs FP32).
