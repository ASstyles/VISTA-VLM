# VISTA-VLM V8.1 Forensic Audit of V8.0

**Audit Date:** 2026-12-30T14:44:28Z | **Base Commit:** `f9b942394851bb5daf38c51e3ea4053945805228` | **Audit Target:** `vista-vlm` v8.1.0

## Executive Summary of Root Causes Identified & Fixed

| # | Severity | V8.0 Defect | Root Cause | V8.1 Remediation |
|---|---|---|---|---|
| 1 | **CRITICAL** | Track B `train_loss_seg` plateaued at `1.495 -> 1.491` | `VISTAAnomalyModel.compute_loss()` computed Dice/Tversky/Boundary on `anomaly_map` (diluted 50% by frozen detached `memory_guide_map` floor!) | Supervised `neural_map` / `pixel_logits` directly; added `FocalTverskyLoss` (per-positive-image); added optional `lambda_fused` gate calibration |
| 2 | **HIGH** | `VISTAFullDetector` discarded `f_quarter` (H/4) & used lossy inverse subtraction | `f_half, _ = self.highres_encoder(x)` threw away H/4 features; reconstructed `guide_up` via `(anomaly_map - (1-w)*sig)/w` | Return explicit `memory_guide_map` from `core.forward()`; built FPN fusing **both** H/4 & H/2 + Sobel edge magnitude + optional `CategoryConditioningFiLM` |
| 3 | **HIGH** | Provenance missed untracked files | `is_git_dirty()` called `git status --porcelain --untracked-files=no` | Removed `--untracked-files=no`; added regression test confirming untracked files set `git_dirty=True` |
| 4 | **MEDIUM** | Hardcoded Windows scratch path | `scripts/run_v8_0_experiments.py` set `CACHE_DIR = r"C:\Users\avira\..."` | Replaced with `VISTA_CACHE_DIR` env var / `tempfile.gettempdir()` portable fallback |
| 5 | **MEDIUM** | Python compatibility mismatch | `pyproject.toml` listed Python 3.13 & 3.14 while CI tested only 3.10, 3.11, 3.12 | Removed untested 3.13/3.14 classifiers; aligned CI & metadata to tested matrix |
| 6 | **MEDIUM** | Studio offline fallback fabricated fake boxes | `studio/src/App.tsx` generated fake `[210,180,340,310]` box and `0.6842` score when API unreachable | Replaced with honest `ERROR` / `MODEL_UNAVAILABLE` response with zero fabricated scores or boxes |
| 7 | **LOW** | `.gitignore` omitted `*.ckpt` & `scratch/` | Risk of committing large cloud checkpoints | Added `checkpoints/*.ckpt`, `checkpoints/**/*.ckpt`, and `scratch/` |
| 8 | **HIGH** | Track B trained only on `candle` | Single-category training evidence could not generalize across 12 VisA classes | Trained unified 12-category `VISTA-Full` across ALL 12 VisA categories with `CategoryConditioningFiLM`, LoRA, partial fine-tuning & 3 seeds |
| 9 | **MEDIUM** | V8.0 `save_atomic_checkpoint` missing | No unified `.ckpt` persistence with optimizer/scheduler/scaler/RNG/manifest state | Built `vista_vlm/cloud/runtime.py` with Windows-safe `fsync` atomic saving & manifest verification |
| 10 | **HIGH** | V8.0 VisA provenance was `git_dirty=true`, `is_provisional=true` | Final evaluation ran before committing working tree | Disclosed clearly; V8.1 provenance strictly reflects live `git status --porcelain` |
| 11 | **HIGH** | V8.1 initial `inject_lora_into_dinov2()` injected 0 params | Transformers 5.27.1 flattened `Dinov2Attention` to `blk.attention.{q_proj,v_proj}` (vs 4.x nested `.attention.{query,value}`) | Fixed to support both 4.x & 5.x, verified **49,152** real trainable LoRA params injected, added regression test, and re-ran via `scripts/cloud/train_v8_1.py` |
| 12 | **LOW** | `run_v8_1_experiments.py` Phase 1 `recompute_macro_and_stats()` arg count mismatch | Passed extra positional `model_names` list | Fixed call signature & added `.pt` memory-bank reuse |

## Preserved Historical Artifacts
All V7.x and V8.0 reports under `reports/` remain intact and unmodified.
