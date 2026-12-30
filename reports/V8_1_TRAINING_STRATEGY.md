# VISTA-VLM V8.1 Training Strategy

## Shared Cross-Platform Configuration
Defined in [`configs/training_v8_1.yaml`](../configs/training_v8_1.yaml) with hardware-agnostic hyperparameters. `vista_vlm.cloud.runtime.select_training_profile()` maps precision and micro-batch size dynamically while preserving `effective_batch_size`:
- **Colab G4 (RTX PRO 6000 Blackwell, 96 GB):** BF16, TF32, micro-batch 8.
- **Kaggle T4 / T4x2 (15 GB per GPU):** FP16 (NOT BF16 — T4 lacks native BF16 tensor cores!), micro-batch 4.
- **Local RTX 2050 (4 GB Ampere CC 8.6):** BF16 native (`True`), micro-batch 1, grad accum 4–8.
- **CPU fallback:** FP32, micro-batch 1.

## Synthetic Anomaly Augmentation (Training ONLY)
- Enabled via `SyntheticAnomalyGenerator(anomaly_prob=0.65, tiny_defect_prob=0.45)`.
- Includes pinholes, micro-scratches, tiny chips, localized Perlin stains, self-CutPaste, noise, color jitter, and contrast inversion strictly confined to object foreground.
- **Never** applied to validation, calibration, tuning, or final test data.

## Optimization & Early Stopping
- AdamW with cosine LR decay + warmup + gradient clipping (`max_grad_norm=5.0`).
- Best-epoch selection strictly on real balanced `val_select` (NEVER `test`).
- Crash-safe atomic `.ckpt` persistence (`last.ckpt`, `best.ckpt`, optimizer, scheduler, scaler, RNG state, dataset manifest SHA-256, source commit, hardware info).
