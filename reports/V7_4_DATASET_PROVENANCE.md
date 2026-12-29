# VISTA-VLM V7.4 — Dataset Provenance, Integrity & Licensing Report

## 1. Real Dataset Acquisition & Reconciliation Summary

| Dataset | Status | Categories | Images | Masks | Archive SHA-256 | Verified License | Commercial Use | Source / Manual Action |
|---|---|:---:|---:|---:|---|---|:---:|---|
| **VisA (`2022-09-22`)** | `MOUNTED_AND_VERIFIED` | **12/12** | 10,821 | 1,200 | `2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362` | **Creative Commons Attribution 4.0 International (CC BY 4.0)** | **Yes** (with attribution) | Official AWS S3 (`VisA_20220922.tar`); verified directly against shipped `data/real/visa/LICENSE-DATASET` (SHA-256 `9e5f1b3c610b9c2da5c313bf81d577a7d1acec686bdb0384edefa6df0f90cd94`). |
| **MVTec AD (`1.0`)** | `ABSENT_OR_INCOMPLETE` | 0/15 | 0 | 0 | `4e3415c8...` (catalog ref) | CC BY-NC-SA 4.0 | No (Non-Commercial) | Registration required at https://www.mvtec.com/company/research/datasets/mvtec-ad. |
| **BTAD (`1.0`)** | `ABSENT_OR_INCOMPLETE` | 0/3 | 0 | 0 | `4b17540e...` (catalog ref) | Research Use Only (`LICENSE_UNVERIFIED` locally) | No | Official UVA host (`dm.infor.uva.es`) unreachable; see https://github.com/dataset-ninja/btad. |
| **MPDD (`1.0`)** | `ABSENT_OR_INCOMPLETE` | 0/6 | 0 | 0 | `d4e287a2...` (catalog ref) | CC BY-NC 4.0 | No (Non-Commercial) | Manual link via https://github.com/stepanje/MPDD. |

**Gate B Status:** `PARTIAL` (1 of 4 real industrial datasets — full 12-category VisA — verified locally; 3 remain unacquired due to manual registration/unreachable host).

## 2. VisA License Contradiction Resolution

In V7.3, `data/manifests/real/visa_acquisition_manifest.json` recorded `"Custom Amazon License (Research Use Only)"` and `"commercial_use_permitted": false`, contradicting `scripts/acquire_datasets.py` and the actual dataset archive.

Direct inspection of `data/real/visa/LICENSE-DATASET` (395 lines, SHA-256 `9e5f1b3c610b9c2da5c313bf81d577a7d1acec686bdb0384edefa6df0f90cd94`) confirmed the shipped text is verbatim **Creative Commons Attribution 4.0 International Public License (CC BY 4.0)**. The manifest has been reconciled in V7.4, preserving an audit note documenting the earlier discrepancy.

## 3. Portable Path Remediation

Machine-specific absolute path `C:\Users\avira\Desktop\VISTA-VLM\data\real\visa` was removed from `data/manifests/real/visa_acquisition_manifest.json` and replaced with POSIX relative path `data/real/visa`. Both `scripts/acquire_datasets.py` and `vista_vlm/data/manifest_manager.py` now include portable relative-path helpers.

## 4. Split Integrity & Data Hygiene

- Official VisA `split_csv/1cls.csv` is used for all 12 categories (`candle`, `capsules`, `cashew`, `chewinggum`, `fryum`, `macaroni1`, `macaroni2`, `pcb1`, `pcb2`, `pcb3`, `pcb4`, `pipe_fryum`).
- Partitions are strictly disjoint: `train` (normal only) / `val_calibration` (normal only, split-conformal) / `val_tuning` (labelled normal + anomaly, pixel threshold & selective policy tuning) / `test` (untouched blind evaluation).
- Deep scan verified: `0` broken images, `0` broken masks, `0` missing anomaly masks, `0` exact duplicate file groups across all `10,821` images and `1,200` masks.
- Full dataset archives remain strictly `.gitignore`d and are never committed to Git.
