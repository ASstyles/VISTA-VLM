# VISTA-VLM V7.3 — Controlled Single-Factor Ablation Study

**Date:** 2026-12-29  
**Artifacts:** `experiments/v7_3/ablation_synth_bottle.json`, `experiments/v7_3/ablation_synth_bottle_v2.json`  
**Backbone:** Verified pretrained `facebook/dinov2-small` (`ed25f3a31f`, SHA-256 `ae1e99fcefd5...`, `weights_status=pretrained_verified`)  
**Dataset Provenance:** `procedural_synthetic_benchmark_fixture` (**`is_real=false`**, `mvtec/bottle`: `train=20`, `val_tuning=7`, `test=28`)  
**Thresholding Discipline:** Pixel threshold `t` tuned **strictly on `val_tuning`**, evaluated read-only on untouched `test`.

> **Important Scope Note:** These single-factor ablations evaluate **pure memory-bank localization** (patch-level features upsampled from `37 × 37` to `518 × 518` without the trained SE decoder) on the isolated synthetic regression fixture so individual architectural factors are isolated without confounding decoder variance. Real-data VisA results are reported separately in `reports/V7_3_REAL_DATA_QUALIFICATION.md`.

---

## 1. Key Discovery 1 — Memory Calibration Saturation Fix (`linear_clamp` → `exp_monotonic`)

In `ablation_synth_bottle.json` (run 1, legacy `linear_clamp`), **15 of 19** configurations suffered `IoU = 0.0000, Dice = 0.0000` despite `AUPRO > 0.95`. Inspection showed that pretrained DINOv2 anomaly distances cluster 3–6× above `ref_p99`, so `clamp((d - ref_min) / scale_range, 0, 1)` flattened anomalous patches to `1.0000`, causing `val_tuning` to select `t = 1.0000` (`pred > 1.0` → empty mask).

Switching to smooth monotonic exponential scaling (`1 - exp(-max(0, (d - ref_min)/scale_range) * ln(2))`):

| Configuration | Image AUROC | Pixel AUROC | AUPRO | IoU | Dice | `val_tuning` `t` |
|---|---:|---:|---:|---:|---:|---:|
| `v72_linear_clamp_b4_8` | `1.0000` | `0.9959` | `0.9828` | `0.0000` | `0.0000` | `1.0000` |
| **`v73_exp_monot_b4_8`** | **`1.0000`** | **`0.9963`** | **`0.9908`** | **`0.2846`** | **`0.4431`** | `0.7314` |

**Gain:** `+0.2846 IoU`, `+0.4431 Dice`, `+0.0080 AUPRO` purely from preserving monotonic dynamic range above `ref_p99`.

---

## 2. Key Discovery 2 — Per-Block L2 Normalization & Intermediate Block Selection

Raw concatenation of DINOv2 blocks `[4, 8, 12]` lets Block 12's larger norm scale (`min=3.31, med=4.72`) dominate Block 4's fine spatial features (`min=0.68, med=1.01`). Per-block L2 normalization restores balanced multi-scale weighting:

| Configuration | Image AUROC | Pixel AUROC | AUPRO | IoU | Dice | `val_tuning` `t` |
|---|---:|---:|---:|---:|---:|---:|
| `blocks_12_only_exp` | `1.0000` | `0.9962` | `0.9854` | `0.2330` | `0.3780` | `0.9461` |
| `blocks_8_12_exp` | `1.0000` | `0.9963` | `0.9856` | `0.2584` | `0.4107` | `0.9310` |
| `blocks_4_8_12_raw` | `1.0000` | `0.9962` | `0.9855` | `0.2081` | `0.3445` | `0.9456` |
| `blocks_4_8_12_l2norm` | `1.0000` | `0.9968` | `0.9927` | `0.2969` | `0.4578` | `0.7400` |
| **`blocks_4_8_l2norm` (adopted default)** | **`1.0000`** | **`0.9972`** | **`0.9937`** | **`0.3559`** | **`0.5250`** | `0.7102` |

Both `calibration_mode="exp_monotonic"` and `memory_l2_normalize=True` are now integrated as defaults in `vista_vlm/models/memory_bank.py` and `vista_vlm/models/vista_model.py` (with automatic backward compatibility for legacy V7.2 checkpoints).

---

## 3. Coreset Size, k-NN Aggregation & Smoothing Sweeps (`blocks=[4, 8]`, L2-normalized)

| Variant | Image AUROC | Pixel AUROC | AUPRO | IoU | Dice | `val_tuning` `t` |
|---|---:|---:|---:|---:|---:|---:|
| `coreset_250_l2` | `1.0000` | `0.9972` | `0.9936` | `0.3621` | `0.5317` | `0.5897` |
| `coreset_500_l2` | `1.0000` | `0.9973` | `0.9937` | `0.3666` | `0.5365` | `0.6666` |
| `coreset_1500_l2` | `1.0000` | `0.9972` | `0.9936` | `0.3582` | `0.5275` | `0.7208` |
| `knn_1_1nn_l2` | `1.0000` | `0.9972` | `0.9937` | `0.3582` | `0.5275` | `0.5547` |
| `knn_3_dw_l2` (distance-weighted) | `1.0000` | `0.9972` | `0.9937` | `0.3541` | `0.5230` | `0.6542` |
| `knn_5_mean_l2` | `1.0000` | `0.9972` | `0.9937` | `0.3604` | `0.5298` | `0.7377` |
| `smooth_sigma_1_0_l2` | `1.0000` | `0.9972` | `0.9937` | `0.3573` | `0.5265` | `0.7101` |
| `smooth_sigma_2_0_l2` | `1.0000` | `0.9973` | `0.9937` | `0.3603` | `0.5297` | `0.7102` |
| `b4_8_12_l2_s1` | `1.0000` | `0.9968` | `0.9927` | `0.2968` | `0.4578` | `0.7401` |

**Observations:**
- Coreset size `500`–`1500`, `k=1..5`, and smoothing `sigma=0..2` all cluster tightly (`AUPRO 0.9936–0.9937`, `Pixel AUROC 0.9972–0.9973`), showing the gain is dominated by **authentic pretrained DINOv2 representations + exponential calibration + per-block L2 normalization**, not fragile hyperparameter tuning.
- Pure `37 × 37` patch-map IoU (`0.3559–0.3666`) is bounded by the `14 × 14` ViT patch stride producing coarse halos around thin defects; the **progressive SE segmentation decoder** with Block 4/8 lateral skips and Sobel boundary loss is required to sharpen pixel boundaries.
- Not run as separate single-factor ablations on CPU due to compute budget: per-loss toggles (Focal/Dice/Tversky/Boundary), synthetic augmentation variants, and full multi-seed decoder training — marked incomplete for future GPU execution.

---

## 4. Defect-Size-Stratified Recall (`blocks_4_8_l2norm`, untouched test set)

| Defect Size Bin | Region Count | Detected (`overlap >= 0.10`) | Recall | Mean Overlap |
|---|---:|---:|---:|---:|
| `tiny (<0.1%)` | `431` | `381` | `88.40%` | `86.02%` |
| `small (0.1–1%)` | `7` | `7` | `100.00%` | `90.68%` |
| `medium (1–5%)` | `3` | `3` | `100.00%` | `71.97%` |
| `large (>5%)` | `0` | `0` | `n/a` | `n/a` |

_(Note: On `tiny (<0.1%)` synthetic specks, `mean_overlap` is high while global pixel IoU is lower due to false-positive patch halos around each defect at the `14×14` patch stride.)_
