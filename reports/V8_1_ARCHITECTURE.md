# VISTA-VLM V8.1 Three-Track Architecture

## Track A — `VISTA-Memory` (Non-Parametric Reference)
- **Backbone:** Verified `facebook/dinov2-small` (`ed25f3a31f01632728cabb09d1542f84ab7b0056`, SHA-256 `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`).
- **Features:** Multi-layer `[4, 8, 12]`, L2-normalized, 4,000-patch approximate greedy k-center coreset, mean 3-NN GEMM search, Gaussian smoothing (`σ=2.5`).
- **V8.1 Addition:** `AdaptiveROIRefiner` performs a fast global 518×518 pass and triggers 2.2× zoomed ROI passes (`0.45×0.45` window upscaled to 518×518) ONLY when peak score >= `val_calibration` 85th-percentile threshold.

## Track B — `VISTA-Full` (Learned Multi-Category Architecture)
- **Direct Memory Guide Residual Fusion:** `VISTAAnomalyModel.forward()` now exposes `memory_guide_map` directly — removing V8.0's lossy inverse subtraction/division.
- **FPN High-Resolution RGB + Edge Skip Encoder:** Combines RGB + luminance Sobel edge magnitude at `H/2` and `H/4` (eliminating V8.0's dead `f_quarter` branch).
- **Category Conditioning FiLM:** `CategoryConditioningFiLM` (`nn.Embedding(13, 32)` → zero-init MLP γ/β) supports unified multi-category inference with `"generic"` fallback at index 0.
- **LoRA & Partial Fine-Tuning:** `LoRALinear` (zero-init B) injects adapters into attention Q/V projections of the last 4 DINOv2 blocks (`enable_lora()`).
- **V8.1 Loss:** Neural-direct `BinaryFocalLoss + DiceLoss + TverskyLoss + FocalTverskyLoss (α=0.75, β=0.25, γ=1.33) + SobelBoundaryLoss + Aux + Image BCE + Fused Gate Dice`.

## Track C — `VISTA-Verify` (Optional Advisory CLIP)
- Verified `openai/clip-vit-base-patch16` (`57c216476eefef5ab752ec549e440a49ae4ae5f3`).
- Multi-template prompt ensembles (`ensemble_winclip_v8`, `ensemble_industrial_v8`) + optional multi-crop ROI scoring.
- Strictly advisory; raw cosine similarity margins are NOT calibrated probabilities.

## Distilled Student — `VISTATinyStudent`
- Compact 3-stage FPN CNN (~176,162 params) trained via soft-map distillation from VISTA-Memory + synthetic defect supervision for high-speed edge/CPU deployment.
