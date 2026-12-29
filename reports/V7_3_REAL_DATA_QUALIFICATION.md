# VISTA-VLM V7.3 — Real Industrial Dataset Qualification Report

**Date:** 2026-12-29  
**Dataset Audit Tool:** `scripts/acquire_datasets.py --audit`  
**Real-Data Acquisition Manifest:** `data/manifests/real/visa_acquisition_manifest.json` (`sha256: 3f2bca2eb7ed73b39a2e172b8df78bf3d0a80f4880c37d494b582e98631ddcdf`)  
**Gate B Status:** **`PARTIAL`** (1 of 4 official datasets acquired, verified, and evaluated; 3 require manual/external acquisition).

---

## 1. Official Dataset Acquisition & Integrity Matrix

| Dataset | Acquired | License Verified | Integrity Verified | Real-Data Evaluation | Notes / Blocker |
|---|:---:|:---:|:---:|:---:|---|
| **VisA (`VisA_20220922`)** | **YES** | **YES (`CC BY 4.0`, shipped `LICENSE-DATASET`)** | **YES** (`10,821` imgs, `1,200` masks, `0` broken, `0` missing masks, `0` dupes in 2,000 hashed) | **YES (3-category pilot: `candle`, `capsules`, `pcb1`)** | Public Amazon S3 tarball (`1,929,840,640` bytes, SHA-256 `2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362`). |
| **MVTec AD** | **NO** | Checked (`CC BY-NC-SA 4.0`) | NO | NO | Legacy `mydrive.ch` URL returns **HTTP 404**; free non-commercial registration form required at https://www.mvtec.com/company/research/datasets/mvtec-ad. |
| **BTAD** | **NO** | Checked (Research Use Only) | NO | NO | Legacy host `dm.infor.uva.es` fails DNS resolution; obtain manually via https://github.com/dataset-ninja/btad. |
| **MPDD** | **NO** | Checked (`CC BY-NC 4.0`) | NO | NO | Official GitHub (`https://github.com/stepanje/MPDD`) is a webpage requiring manual download. Name corrected from V7.2's erroneous *"Mobile Phone"* to **Metal Parts Defect Dataset**. |

---

## 2. Critical Real-Data Bugs Discovered & Fixed

Running on real official VisA uncovered **three** defects invisible on synthetic fixtures:

1. **Category Count Bug (`vista_vlm/data/visa.py`):** Official VisA has **12 categories** (`macaroni1` and `macaroni2` separately), not 11 (`macaroni`). Fixed `VISA_CATEGORIES` and `tests/test_v7_2_datasets.py`.
2. **Inaccurate Legacy Metadata (`scripts/acquire_datasets.py`):**
   - Legacy VisA SHA-256 (`8d3ea51f08e1...`) did not match the actual AWS S3 tarball (`2eb8690c803a...`).
   - Actual shipped `LICENSE-DATASET` inside `VisA_20220922.tar` is **CC BY 4.0** (not Custom Amazon License).
3. **CRITICAL Silent Mask-Zeroing Bug (`vista_vlm/data/transforms.py`):**
   - Official VisA anomaly masks encode defect instances as `uint8` integer IDs (`{0, 1}`, `{0, 2}`, `{0, 3}`, ...), **not** `{0, 255}`.
   - `TF.to_tensor()` divided IDs `1..50` by `255.0` → `0.0039..0.196`, which failed `(mask_tensor > 0.2)` and silently zeroed **19 of 20** `candle` masks!
   - Fixed via `0 < max < 128` binarization `(m_np > 0) * 255` in the `PIL.Image` branch, verified across real `candle` (`20/20`, `min=6 px`), `capsules` (`25/25`, `min=22 px`), and `pcb1` (`20/20`, `min=288 px`). Added regression test `test_vista_transform_preserves_uint8_01_pil_masks`.

---

## 3. Official VisA Split Protocol Verification

`VisADataset` parsed `data/real/visa/split_csv/1cls.csv` with **zero errors**:

| Category | `train` (normal) | `val_calibration` (normal) | `val_tuning` (norm+anom) | `test` (norm+anom) | Pilot Subsample Used |
|---|---:|---:|---:|---:|---|
| `candle` | 720 | 180 | 40 | 160 | `30 / 4 val_sel / 24 / 24 / 40` |
| `capsules` | 434 | 108 | 32 | 128 | `30 / 4 val_sel / 24 / 24 / 40` |
| `pcb1` | 724 | 180 | 40 | 160 | `30 / 4 val_sel / 24 / 24 / 40` |

Strict directory separation maintained:
- `data/real/visa/` — genuine dataset (gitignored, NEVER committed)
- `data/synthetic_fixtures/` — isolated CI/regression fixtures only
- `data/manifests/real/` — reproducible acquisition manifest JSON

---

## 4. Real-Data Evaluation Result Summary

See `reports/V7_3_DETECTION_ACCURACY.md` for full baseline and per-category tables. On the 3-category real VisA pilot (`is_real=true`, `official_visa_split_csv`, `backbone=facebook/dinov2-small`, **provisional** `git_dirty=true` CPU run):
- **Macro VISTA-VLM V7.3:** Image AUROC `0.8933`, Pixel AUROC `0.9803`, **AUPRO `0.9430` (>= `0.92` target!)**, IoU `0.1963`, Dice `0.3249`, FAR `18.33%`.
- Remaining gap to full Gate B/C requires acquiring MVTec AD, BTAD, and MPDD, scaling training beyond the 30-image CPU pilot (`720`+ normal images available per VisA category!), and full multi-seed GPU execution.
