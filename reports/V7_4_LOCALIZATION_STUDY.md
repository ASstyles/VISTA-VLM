# VISTA-VLM V7.4 — Defect Localization & Defect-Size Study

## 1. Defect-Size Stratification (5,943 Real Connected Defect Regions, 12 VisA Categories)

| Defect Size Bin (% of image area) | Total Regions | Mean Recall | Mean Overlap |
|---|---:|---:|---:|
| **`tiny (<0.1%)`** | **`5,228`** (87.9%) | `0.2434` | `0.2210` |
| `small (0.1–1%)` | `567` (9.5%) | `0.6246` | `0.4344` |
| `medium (1–5%)` | `106` (1.8%) | **`0.8082`** | **`0.5024`** |
| `large (>5%)` | `42` (0.7%) | `0.7250` | `0.4061` |

## 2. Quantitative Root Cause of the IoU / Dice Gap

- **87.9% of all connected defect regions (`5,228 / 5,943`) in real VisA occupy `< 0.1%` of the image area** — comparable to or smaller than a single `14×14` DINOv2 ViT patch stride (`0.073%` of `518×518` = 1 patch cell!).
- Coarse `37×37` feature maps smoothed with `σ=8px` dramatically improve **Pixel AUROC (`0.9824`)**, **pcb1 Dice (`0.8033`)**, and **overall IoU vs PatchCore (`+0.0379`)**, but still dilate sub-patch defects into patch-sized halos — depressing IoU on sparse/tiny-defect categories (`fryum`: `0.0634`, `macaroni1`: `0.0603`, `macaroni2`: `0.0658`).
- **Next research leverage:** Multi-resolution overlapping tiled inference (`2×2` / `3×3` high-res crops), smaller-stride CNN skip features fused with DINOv2 tokens, or register-enhanced DINOv2-L/14 with higher input resolution.
- **Visual overlays:** `experiments/v7_4/figures/localization_examples.png` and `experiments/v7_4/figures/baseline_comparison_iou.png`.
