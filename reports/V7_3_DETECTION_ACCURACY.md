# VISTA-VLM V7.3 — Detection & Localization Accuracy Report

**Date:** 2026-12-29  
**Real-Data Artifact:** `reports/v7_3_qualification/v7_3_real_visa_pilot_s42.json` (**`is_real=true`**, **provisional** `git_dirty=true`)  
**Synthetic Ablation Artifact:** `experiments/v7_3/ablation_synth_bottle_v2.json` (**`is_real=false`**, strictly isolated)  
**Backbone:** Verified pretrained `facebook/dinov2-small` (`ed25f3a31f`, SHA-256 `ae1e99fcefd5...`, `weights_status=pretrained_verified`)

> **Scientific Separation Rule:** Real industrial VisA metrics and procedural synthetic fixture metrics are **never mixed**. Historical V7.2 synthetic numbers used an uninitialized random ViT stub and cannot be compared directly to real VisA numbers.

---

## 1. Real Industrial VisA Pilot Results (`official_visa_split_csv`, `N_train=30`, `N_test=40/cat`)

All three methods use the **exact same verified pretrained `facebook/dinov2-small` representations** and leak-free `val_tuning` threshold calibration (zero test-label snooping):

| Model (Pretrained DINOv2) | Image AUROC | Pixel AUROC | AUPRO | IoU | Dice | FAR |
|---|---:|---:|---:|---:|---:|---:|
| PaDiM | `0.6592` | `0.9253` | `0.7325` | `0.0265` | `0.0514` | `68.33%` |
| PatchCore | **`0.8983`** | `0.9687` | **`0.9443`** | `0.1952` | **`0.3258`** | `28.33%` |
| **VISTA-VLM V7.3 (2 epochs)** | `0.8933` | **`0.9803`** | `0.9430` | **`0.1963`** | `0.3249` | **`18.33%`** |
| **Research Target** | `>= 0.98` | `>= 0.99` | `>= 0.92` | `>= 0.68` | `>= 0.80` | `<= 5.0%` |
| **Status (3-cat pilot)** | **`FAIL`** | **`FAIL`** | **`PASS`** | **`FAIL`** | **`FAIL`** | **`FAIL`** |

### Per-Category Breakdown (Real VisA)

| Category | Model | Img AUROC | Pix AUROC | AUPRO | IoU | Dice | FAR | Selective Policy |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `visa/candle` | PatchCore | `0.8525` | `0.9751` | `0.9275` | `0.2228` | `0.3644` | `65.00%` | — |
| `visa/candle` | PaDiM | `0.6425` | `0.9661` | `0.8879` | `0.0411` | `0.0790` | `75.00%` | — |
| `visa/candle` | **VISTA-VLM V7.3** | **`0.9075`** | **`0.9920`** | **`0.9323`** | **`0.2411`** | **`0.3886`** | **`10.00%`** | `NO_VALID_OPERATING_POINT` (`cov=0%`) |
| `visa/capsules` | PatchCore | **`1.0000`** | `0.9539` | `0.9715` | **`0.1596`** | **`0.2752`** | **`0.00%`** | — |
| `visa/capsules` | PaDiM | `0.6827` | `0.9097` | `0.6287` | `0.0276` | `0.0538` | `80.00%` | — |
| `visa/capsules` | **VISTA-VLM V7.3** | **`1.0000`** | **`0.9742`** | **`0.9753`** | `0.1229` | `0.2188` | **`0.00%`** | `NO_VALID_OPERATING_POINT` (`cov=0%`) |
| `visa/pcb1` | PatchCore | **`0.8425`** | **`0.9771`** | **`0.9338`** | `0.2031` | `0.3377` | **`20.00%`** | — |
| `visa/pcb1` | PaDiM | `0.6525` | `0.9001` | `0.6808` | `0.0108` | `0.0214` | `50.00%` | — |
| `visa/pcb1` | **VISTA-VLM V7.3** | `0.7725` | `0.9746` | `0.9213` | **`0.2250`** | **`0.3674`** | `45.00%` | `VALID_EMPIRICAL_UNBOUNDED` (`0/20` FP, `ub95=13.91%`) |

---

## 2. Defect-Size-Stratified Analysis on Real VisA (`VISTA-VLM V7.3`)

| Category | Tiny (`<0.1%` area) Recall / Overlap | Small (`0.1–1%`) Recall / Overlap | Medium (`1–5%`) Recall / Overlap | Large (`>5%`) Recall / Overlap |
|---|---:|---:|---:|---:|
| `visa/candle` | **`73.6%`** (`92/125`) / `0.696` | `88.9%` (`8/9`) / `0.612` | `100%` (`1/1`) / `0.389` | `n/a` |
| `visa/capsules` | **`7.5%`** (`3/40`) / `0.041` | `88.9%` (`8/9`) / `0.519` | `37.5%` (`3/8`) / `0.072` | `n/a` |
| `visa/pcb1` | **`6.5%`** (`3/46`) / `0.029` | `68.8%` (`11/16`) / `0.367` | `100%` (`2/2`) / `0.556` | `100%` (`3/3`) / `0.256` |

**Diagnosis of weak small-defect categories (`capsules`, `pcb1`):**
- On `candle`, tiny-defect recall reaches `73.6%` and Pixel AUROC reaches **`0.9920`**.
- On `capsules` and `pcb1`, only **30 normal training images** (out of `434` and `724` available!) were used in this CPU pilot, leaving complex PCB trace layouts and capsule orientations severely under-represented in the nominal coreset.
- Patch stride `14 × 14` (`37 × 37` feature grid) produces wide halos around sub-patch defects (`min_anom_px = 6 px` on `candle`, `22 px` on `capsules`), explaining why **AUPRO (`0.9430`) and Pixel AUROC (`0.9803`) are strong while binary IoU (`0.1963`) / Dice (`0.3249`) lag**.
- Only **2 epochs** of synthetic-anomaly decoder training were run on CPU; the decoder has not converged to real VisA defect boundary statistics.

---

## 3. Historical Synthetic Regression Context (Separate Protocol — NOT Directly Comparable)

| Version | Dataset | Backbone Status | Image AUROC | Pixel AUROC | AUPRO | IoU | Dice | FAR |
|---|---|---|---:|---:|---:|---:|---:|---:|
| V7.2 (historical) | Synthetic 6-cat | `uninitialized_random_frozen_stub` | `0.9714` | `0.9840` | `0.8859` | `0.5884` | `0.7351` | `1.39%` |
| V7.3 Ablation (`blocks_4_8_l2norm`, memory-only) | Synthetic `bottle` | `pretrained_verified` | `1.0000` | `0.9972` | `0.9937` | `0.3559` | `0.5250` | — |

_Note: 5-seed validation (`seeds=[42..46]`) and full-dataset (`434–724` normal training images/category) VisA runs remain **incomplete** due to local CPU-only PyTorch compute limits (RTX 2050 4 GB GPU has no CUDA wheel in Python 3.14)._

---

## 4. Baselines Excluded for Scientific Integrity

- **WinCLIP / AnomalyCLIP**: `vista_vlm/models/backbones/clip_vision.py` uses randomly initialized custom ViT/text layers (not pretrained CLIP weights). Excluded so random outputs are never presented as zero-shot VLM baselines.
- **EfficientAD**: Not run in the CPU pilot due to compute budget.
