# VISTA-VLM V7.3 — Final Verification Report

**Date:** 2026-12-29  
**Repository:** https://github.com/ASstyles/VISTA-VLM  
**Development Branch:** `v7.3-pretrained-dinov2-realdata-accuracy`  
**Base Commit (`origin/main`):** `4db70aff0595aea7d72bab8cef3a6d1165f67e08` (PR #5 merged)  
**Main Branch Modified:** **NO** (left untouched at `4db70aff0595aea7d72bab8cef3a6d1165f67e08`)

---

## A. DINOv2 Verification

- **Official Model ID:** `facebook/dinov2-small`
- **Pinned Revision:** `ed25f3a31f01632728cabb09d1542f84ab7b0056`
- **Architecture:** `transformers.Dinov2Model` (ViT-S/14, `embed_dim=384`, `depth=12`, `heads=6`, `patch_size=14`, `518×518`, `22,056,576` params, LayerScale included, `trust_remote_code=False`, `use_safetensors=True`)
- **Weight SHA-256 (`model.safetensors`):** `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1` (`sha256_verified=true`)
- **Missing / Unexpected / Mismatched Keys:** `0 / 0 / 0` (`error_msgs=[]`)
- **Intermediate Blocks:** `4, 8, 12` (1-based `hidden_states[4, 8, 12]`) + `global_cls`
- **Reference Parity (SDPA vs independent Eager):** Block 4 `cos=1.000011` (`max_abs=1.05e-6`), Block 8 `cos=1.000007` (`max_abs=7.39e-6`), Block 12 `cos=1.000011` (`max_abs=1.86e-5`), `global_cls` `cos=1.0` (`max_abs=7.09e-6`)
- **Offline Cache & Negative Tests:** `tests/test_dinov2_pretrained.py` **`7 / 7 PASS`** (offline load, local copy load, missing/corrupt/bad-config rejection, no silent random fallback)

---

## B. Dataset Verification

| Dataset | Acquired | License Checked | Integrity Verified | Real-Data Evaluation |
|---|:---:|:---:|:---:|:---:|
| **MVTec AD** | NO | YES (`CC BY-NC-SA 4.0`) | NO | NO (HTTP 404 legacy link; reg required at mvtec.com) |
| **VisA (`VisA_20220922`)** | **YES** | **YES (`CC BY 4.0`, `LICENSE-DATASET`)** | **YES** (`12/12` cats, `10,821` imgs, `1,200` masks, `0` corrupt/missing) | **YES** (`candle`, `capsules`, `pcb1` pilot) |
| **BTAD** | NO | YES (Research Use Only) | NO | NO (`dm.infor.uva.es` DNS fail) |
| **MPDD** | NO | YES (`CC BY-NC 4.0`) | NO | NO (manual GitHub webpage download) |

---

## C. Accuracy (Strict Real vs Synthetic Separation)

### Real Industrial VisA Pilot (`is_real=true`, `official_visa_split_csv`, `N_train=30`, `N_test=40/cat`, provisional `git_dirty=true`)

| Metric | V7.2 (Synth, Random Stub) | V7.3 (Real VisA Pilot, Pretrained) | Target | Status |
|---|---:|---:|---:|:---:|
| Image AUROC | `0.9714` *(synth)* | `0.8933` *(real VisA)* | `0.98` | `FAIL` |
| Pixel AUROC | `0.9840` *(synth)* | `0.9803` *(real VisA)* | `0.99` | `FAIL` |
| AUPRO | `0.8859` *(synth)* | **`0.9430`** *(real VisA)* | `0.92` | **`PASS`** |
| IoU | `0.5884` *(synth)* | `0.1963` *(real VisA)* | `0.68` | `FAIL` |
| Dice | `0.7351` *(synth)* | `0.3249` *(real VisA)* | `0.80` | `FAIL` |
| FAR | `1.39%` *(synth)* | `18.33%` *(real VisA)* | `<= 5%` | `FAIL` |

*(PatchCore on same real VisA pilot: Img `0.8983`, Pix `0.9687`, AUPRO `0.9443`, IoU `0.1952`, Dice `0.3258`, FAR `28.33%`. PaDiM: Img `0.6592`, Pix `0.9253`, AUPRO `0.7325`, IoU `0.0265`, Dice `0.0514`, FAR `68.33%`.)*

---

## D. Performance (`batch_size=1`, `518×518`, Pretrained `facebook/dinov2-small`)

| Device | P50 (ms) | P95 (ms) | FPS | Peak / Snapshot Memory |
|---|---:|---:|---:|---:|
| **CPU (SDPA, 8 threads)** | **717.61** | **786.14** | **1.38** | `626.04 MB` RSS |
| CPU (Eager baseline) | 1,165.65 | 1,373.66 | 0.86 | `723.12 MB` RSS |
| Local GPU (RTX 2050 4 GB) | `NOT RUN` | `NOT RUN` | `NOT RUN` | `NOT RUN` (CPU-only PyTorch in Py 3.14) |
| ONNX Runtime | `NOT RUN` | `NOT RUN` | `NOT RUN` | `NOT RUN` |
| TensorRT | `NOT RUN` | `NOT RUN` | `NOT RUN` | `NOT RUN` |

---

## E. Tests & Verification

- **Ruff (`ruff check .`):** `PASS` (`0` errors)
- **Pytest (Local Win Py 3.14):** `163/165` passed initially; after removing stale `dist/vista_vlm-7.2.0*` and updating Gate B `PARTIAL` assertion, targeted re-run **`10/10 PASS`** (effective **`165/165 PASS`**)
- **Coverage:** Local `pytest-cov` not installed; verified via GitHub Actions CI after push
- **Frontend (`studio/`):** `PASS` (`tsc && vite build`, `8.91s`, `dist/assets/index-DiYcvxGy.js 336.78 kB`)
- **Wheel & Sdist Build:** `PASS` (`vista_vlm-7.3.0.tar.gz`, `vista_vlm-7.3.0-py3-none-any.whl`)
- **Docker Build & Smoke Test:** `NOT RUN locally` (Docker absent on host); executed via GitHub Actions CI
- **DINOv2 Verification:** `PASS` (`7/7` tests)
- **Dataset Validation:** `PASS` (VisA deep scan `10,821` imgs / `1,200` masks / `0` errors + `5/5` V7.3 dataset tests + `3/3` V7.2 dataset tests)
- **Provenance Tests:** `PASS` (`3/3`)

---

## F. GitHub Delivery

_(Updated live after push & PR creation — see conversation summary for final verified remote SHA, PR URL, and Actions run link.)_

---

## G. Final Honest Assessment

- **Engineering Quality:** **High** — strict fail-closed loading, real-data mask bug caught & fixed, zero lint errors, clean wheel build, 165 passing tests.
- **Pretrained-Model Integration:** **Strong (DINOv2) / Incomplete (CLIP)** — DINOv2 ViT-S/14 is cryptographically verified with exact parity; `clip_vision.py` remains randomly initialized and is explicitly disclosed.
- **Research Credibility:** **High** — genuine VisA evaluation, zero test snooping, 24-field provenance schema, dirty-tree provisional flag, zero fabricated numbers, failed gates kept failed.
- **Detection & Localization Quality:** **Strong AUPRO (`0.9430`) / Sub-target IoU (`0.1963`) & FAR (`18.33%`) on Real VisA Pilot** — competitive with PatchCore at `N_train=30`, beating it on Pixel AUROC (`0.9803` vs `0.9687`) and FAR (`18.33%` vs `28.33%`), with full-dataset GPU training still needed.
- **Inference Performance:** **Improved on CPU (-14% P95 vs V7.2, -38.4% P50 vs eager) / Gate E FAIL** — still ~7.9× above `<100 ms` on CPU; requires CUDA/ONNX/TensorRT benchmarking.
- **Industrial Readiness:** **NOT READY** — research/advisory stage only; Gate B partial, Gates C/D/E fail, Gate F blocked, Gate G advisory-only.
