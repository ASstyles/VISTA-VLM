# VISTA-VLM V8.2: Vision Intelligence through Spatial and Textual Alignment

[![CI](https://github.com/ASstyles/VISTA-VLM/actions/workflows/ci.yml/badge.svg)](https://github.com/ASstyles/VISTA-VLM/actions)
[![Version](https://img.shields.io/badge/version-8.2.0-blue.svg)](https://github.com/ASstyles/VISTA-VLM)
[![Python 3.10-3.12](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Safety: Advisory Only](https://img.shields.io/badge/Safety-Non--Safety%20Advisory%20Only-yellow.svg)](docs/SAFETY_OPERATIONS.md)

An open-source, reproducible industrial visual anomaly detection, dense spatial localization, and multimodal verification platform built to run safely on consumer 4 GB VRAM laptops (RTX 2050), zero-cost cloud GPUs (Colab G4 / Kaggle T4), and CPU fallback.

> [!CAUTION]
> **Functional Safety Mandate:** VISTA-VLM V8.2 is strictly **non-safety-related advisory quality inspection software**. No SIL (IEC 61508) or PL (ISO 13849-1) certification is claimed or implied. It must **never** replace physical E-Stops, light curtains, or certified safety interlocks. See [`docs/SAFETY_OPERATIONS.md`](docs/SAFETY_OPERATIONS.md).

---

## What Changed in V8.2

- **Tiny-Defect Localization Breakthrough (`vista_vlm/models/localization_v8_2.py`):** Implemented fast **RGB Guided Filtering**, **half-patch shifted 2×2 Stride-7 grid extraction** (halving DINOv2's 14px patch stride!), Block-4-weighted multi-layer distance, peak-relative hysteresis thresholding, and **Adaptive ROI 2.0** (batched GPU ROI pass, IoU suppression, uncertainty expansion, median baseline alignment).
- **Upgraded `VISTA-Full` V8.2 (`vista_vlm/models/tracks.py`, `vista_model.py`, `memory_bank.py`):** Replaced V8.1's slow `torch.cdist()` with fast **GEMM k-NN**, upgraded the memory guide from 2 layers (`[4,8]`, 768-d) to full **3 layers (`[4,8,12]`, 1152-d)**, and added **per-category 4,000-patch bank swapping** — closing the gap with `VISTA-Memory` (`0.9046 → 0.9938` Pixel AUROC, `0.8618 → 0.9500` AUPRO, `0.9183 → 0.9473` Image AUROC in just 2 epochs!).
- **Track D — `VISTA-Edge` Pretrained Compact Detectors (`vista_vlm/models/edge_v8_2.py`):** Replaced V8.1's failed 176K scratch student (`0.5156` Img / `0.7256` Pix / `0.0100` IoU) with verified BSD-3-Clause ImageNet-1K pretrained **`mobilenet_v3_small`** and **`resnet18` STFPM** models.
- **Canonical Shared Benchmark & Full V8.2 Cloud Suite:** Locked ONE canonical 480-sample test manifest (`data/manifests/real/visa_v8_2_canonical_benchmark.json`, SHA-256 `e1ad8a3c610d...`) so **all tracks & baselines** evaluate on **identical sample IDs**. Added `configs/training_v8_2.yaml`, `configs/qualification_v8_2.yaml`, all 8 `scripts/cloud/*_v8_2.py` scripts, and AST-verified executable `colab_g4_v8_2_training.ipynb` & `kaggle_v8_2_training.ipynb` notebooks.
- **FastAPI & Studio V8.2:** Added `GET /research/metrics`, updated `GET /tracks` for all 4 tracks, and added `LiveV82ResearchPanel.tsx` rendering real backend artifacts with zero fabricated placeholders.

### V8.2 Canonical Shared-Sample Benchmark (480 Test Images, 12 VisA Categories)

| Model / Track (Identical Sample IDs) | Img AUROC | Pix AUROC | AUPRO | IoU | Dice | FAR | Tiny IoU (`<0.1%`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`VISTA_Memory_V8_2_Stride7_Guided` 🏆** | **`0.9675`** | **`0.9943`** ✅ | **`0.9584`** | **`0.2801`** | **`0.4259`** | **`6.67%`** | `0.0747` |
| `VISTA_Memory_V8_2_AdaptiveROI2_Guided` | `0.9479` | **`0.9947`** ✅ | `0.9544` | `0.2716` | `0.4127` | `9.17%` | **`0.0931`** (+70.5%) |
| `VISTA_Memory_V8_2_Guided` | `0.9642` | `0.9946` ✅ | `0.9547` | `0.2576` | `0.3977` | `10.83%` | `0.0569` |
| `VISTA_Memory_V8_1_Baseline` | `0.9623` | `0.9938` | `0.9525` | `0.2530` | `0.3923` | `12.08%` | `0.0546` |
| `PatchCore_1NN_Baseline` | `0.9579` | `0.9919` | `0.9436` | `0.2515` | `0.3888` | `10.83%` | `0.0570` |
| `PaDiM_DiagMahal_Baseline` | `0.7415` | `0.9625` | `0.8191` | `0.0755` | `0.1298` | `9.17%` | `0.0199` |
| **`VISTA-Full V8.2` (per-cat 4K `[4,8,12]`, 2 ep)** | **`0.9473`** | **`0.9938`** ✅ | **`0.9500`** | **`0.2457`** | **`0.3732`** | `13.75%` | — |
| **`VISTA-Edge` `resnet18` STFPM (256px, 39.1 ms P95)** | **`0.6517`** | **`0.9512`** | **`0.7734`** | **`0.0440`** | **`0.0787`** | — | — |
| **`VISTA-Edge` `mobilenet_v3_small` STFPM (256px, 18.0 ms P95)** | **`0.6467`** | **`0.9387`** | **`0.7437`** | **`0.0401`** | **`0.0754`** | `20.42%` | — |

> Paired 1,000-resample category-stratified bootstrap vs V8.1: `Stride7_Guided` improves IoU **`+0.0272`** (`P(A>B) = 1.000`, 95% CI `[+0.0087, +0.0499]`) and Dice **`+0.0337`** (`P(A>B) = 1.000`, 95% CI `[+0.0115, +0.0593]`). Cloud execution (`Colab G4` / `Kaggle T4x2`): **`BLOCKED_USER_SESSION_REQUIRED`** (`₹0` additional spend). External datasets (`MVTec AD`, `BTAD`, `MPDD`): **`BLOCKED`**. See all 27 reports starting with [`reports/V8_2_FINAL_VERIFICATION.md`](reports/V8_2_FINAL_VERIFICATION.md).

---

## What Changed in V8.1

- **Root-Cause Gradient & Localization Overhaul (`vista_vlm/models/vista_model.py`, `tracks.py`):** Fixed V8.0's stalled Track B loss (`1.495 → 1.491`) by supervising `neural_map` / `pixel_logits` directly (no longer fighting a detached memory-bank baseline), adding per-positive-image **`FocalTverskyLoss`**, returning explicit `memory_guide_map` (fixing lossy inverse subtraction), upgrading `HighResRGBSkipEncoder` to fuse **both** `H/4` and `H/2` + Sobel edge magnitude, adding **`CategoryConditioningFiLM`** for unified 12-category training, **`LoRALinear`** adapters, **`AdaptiveROIRefiner`** coarse-to-fine zoom inference, and **`VISTATinyStudent`** knowledge distillation.
- **Zero-Cost Cloud Training Infrastructure (`vista_vlm/cloud/`, `scripts/cloud/`, `notebooks/cloud/`):** Added hardware discovery (Colab G4 Blackwell BF16, Kaggle T4/T4x2 FP16, RTX 2050 4 GB, CPU), Windows-safe atomic resumable `.ckpt` persistence (`last.ckpt`, `best.ckpt`, optimizer/scheduler/scaler/RNG/manifest state), 8 cloud CLI scripts, and syntax-verified executable Kaggle & Colab G4 notebooks.
- **Forensic V8.0 Integrity Fixes:** Fixed `is_git_dirty()` to detect untracked files, removed hardcoded Windows cache paths from `scripts/run_v8_0_experiments.py`, aligned advertised Python versions to CI (`3.10 | 3.11 | 3.12`), added `*.ckpt` / `scratch/` to `.gitignore`, and removed silent fake offline bounding boxes from Studio (`App.tsx`).
- **Tiny-Defect Synthetic Augmentation (`vista_vlm/data/synthetic.py`):** Added sub-0.1% `generate_tiny_defect_mask()` (pinholes, micro-scratches, tiny chips) and self-CutPaste strictly for training.
- **API & Studio V8.1:** Added `GET /tracks`, `precision_mode` metadata, expanded Studio category dropdown to all 12 VisA classes, and honest `ERROR` / `MODEL_UNAVAILABLE` offline handling.

### V8.1 Headline Real VisA Results (12 Categories, 5-Partition Protocol)

| Model | Image AUROC | Pixel AUROC | AUPRO | IoU | Dice | FAR | Tiny Recall (`<0.1%`) | FP Regions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **V8.1 `VISTA-Memory + Adaptive ROI + CC`** | **`0.9623`** | **`0.9866`** | **`0.9536`** ✅ | **`0.3569`** | **`0.5143`** | **`4.47%`** ✅ | `52.26%` | **`983`** (-68%) |
| V8.1 `VISTA-Memory + Adaptive ROI` | `0.9623` | `0.9862` | `0.9536` ✅ | `0.3568` | `0.5142` | `4.47%` ✅ | **`52.81%`** | `1,397` (-55%) |
| V8.1 `VISTA-Memory Global` | `0.9545` | `0.9846` | `0.9379` | `0.3221` | `0.4705` | `5.54%` | `48.78%` | `3,092` |
| V8.0 `VISTA-Memory` (baseline) | `0.9538` | `0.9842` | `0.9372` | `0.3226` | `0.4734` | `5.68%` | `46.90%` | `2,304` |
| **V8.1 Unified 12-Cat `VISTA-Full` (3-seed FPN+FiLM)** | `0.9183 ± 0.0044` | `0.9046` | `0.8618` | `0.2084` | `0.3449` | — | `39.4%` | — |
| V8.1 Unified `lora_r8_fixed` (49,152 LoRA, val) | `0.8802` (val) | `0.9874` (val) | `0.9177` (val) | `0.2749` (val) | `0.4313` (val) | — | `41.7%` (val) | — |

See the complete 25-report V8.1 research suite under [`reports/`](reports/) starting with [`V8_1_FINAL_VERIFICATION.md`](reports/V8_1_FINAL_VERIFICATION.md).

---

## What Changed in V8.0

- **Leakage-Free 5-Partition Protocol (`vista_vlm/data/splits.py`):** Eliminated V7.4's test-set ablation leakage (`candle`, `capsules`, `pcb1`) using `SplitGuard`, canonical path / sample-ID / SHA-256 overlap checks, and deterministic seeded stratified splitting across `VisADataset`, `BTADDataset`, and `MPDDDataset`. Historical V7.4 exposure is disclosed explicitly.
- **Three Distinct Model Tracks (`vista_vlm/models/tracks.py`):**
  - **Track A — `VISTA-Memory`**: Verified pretrained DINOv2 ViT-S/14 (`[4, 8, 12]`), L2-normalized features, 4,000-patch k-center coreset, mean 3-NN GEMM search, Gaussian smoothing (`σ=2.5`), and optional 2×2 overlapping high-res tiling.
  - **Track B — `VISTA-Full`**: Fixed gradient flow (`scoring_mode="hybrid"`, learnable sigmoid gate initialized `0.50`) + `HighResRGBSkipEncoder` (`H/2` RGB edge skips) + progressive SE-attention decoder + uncertainty disagreement map.
  - **Track C — `VISTA-Verify`**: Optional verified CLIP ViT-B/16 with multi-template normalized prompt ensembles (`ensemble_winclip_v8` selected strictly on `val_select`), reducing single-template spread by `6×` (`0.1578 → 0.0251`).
- **Metric & Mask Integrity Fixes:** Fixed silent `1.0` fallbacks on single-class/empty inputs in `metrics.py`; preserved native PIL mask modes (`I;16`, `P`, `RGB`, `RGBA`) in `base.py`; added full defect-size stratification (Tiny `<0.1%`, Small `0.1–1%`, Medium `1–5%`, Large `>5%`) with region IoU, Dice, Boundary F1, missed, and FP regions.
- **RTX 2050 Performance Breakthrough:** Replaced per-op `autocast` weight casting with pre-cast FP16 `encoder.half()` + FP16 GEMM k-NN — cutting Track A (`VISTA-Memory`, `518×518`) latency from `249.66 ms` P95 (V7.4) to **`69.52 ms` P95 (`41.73 ms` P50, `21.72 FPS`, `247.26 MB` VRAM, `cos=1.000000`)**.
- **FastAPI, Studio & CI Hardening:** Added `POST /verify`, regex category sanitization, `available_tracks` metadata, `VITE_API_BASE_URL` in Studio, `V8.0 Industrial Studio` header, updated `Dockerfile` & `.github/workflows/ci.yml`, and complete 20-report V8.0 evidence suite.

---

## Full 12-Category Real VisA Benchmark (V8.0 5-Partition Protocol)

| Model (Verified Pretrained DINOv2 ViT-S/14) | Image AUROC | Pixel AUROC | AUPRO | IoU | Dice | FAR |
|---|---:|---:|---:|---:|---:|---:|
| **VISTA-Memory V8.0 (Track A)** | **0.9538** | **0.9842** | **0.9372** | **0.3226** | **0.4734** | **5.68%** |
| PatchCore (fair baseline) | 0.9422 | 0.9606 | 0.8856 | 0.2996 | 0.4499 | 5.77% |
| PaDiM (fair baseline) | 0.7487 | 0.9369 | 0.7157 | 0.1039 | 0.1764 | 50.08% |

> **High-Resolution Tiling (`val_select`, 4 cats):** `hybrid_global_tiled` raised tiny-defect (`<0.1%`) recall from `50.67% → 63.90%`, tiny IoU from `0.0679 → 0.1142`, and macro IoU from `0.3572 → 0.3952`.

---

## Release Gate Matrix (V8.0)

<!-- AUTO-GENERATED-GATES:START -->
| Gate | Acceptance Requirement | Status | Machine-Generated Evidence |
|---|---|:---:|---|
| **Gate A** | Engineering, correctness, tests, CI & packaging | `PASS` | Ruff 0 errors, 190/190 pytest passed (incl. leakage/tracks/API/mask/CLIP/DINOv2), Studio tsc & vite build clean, 8.0.0 wheel/sdist built. (Local Docker build skipped: docker CLI absent.) |
| **Gate B** | Genuine industrial dataset acquisition & validation | `PARTIAL` | Mounted verified real datasets: ['visa']. Still absent/manual-action: ['mvtec', 'btad', 'mpdd']. |
| **Gate C** | Real-data detection & localization targets | `FAIL` | Evaluated on all 12 real categories. Failed criteria: Image AUROC 0.9538 < 0.98; Pixel AUROC 0.9842 < 0.99; IoU 0.3226 < 0.68; Dice 0.4734 < 0.80; FAR 5.68% > 5%. |
| **Gate D** | Independent selective-risk validation (<1% FP UB @ 95%) | `FAIL` | Exact one-sided 95% Clopper-Pearson upper bound (<1% FP) requires >=299 zero-failure accepted defects per category on an independent audit split. VisA test split after 5-partition holdout has ~60 defects per category — insufficient for per-category certification. |
| **Gate E** | Qualified hardware inference latency (<100 ms P95) | `PASS` | Warm P95 latency 69.52 ms < 100.0 ms target on cuda. |
| **Gate F** | Physical industrial pilot completed | `BLOCKED` | Requires physical manufacturing site deployment, camera/PLC integration, and shadow-mode validation. |
| **Gate G** | Advisory-only functional safety boundary | `RESTRICTED_ADVISORY_ONLY` | Non-safety-related advisory quality inspection software. No SIL (IEC 61508) or PL (ISO 13849-1) certification claimed. Hardware E-stops must remain independent. |

_Generated by `vista_vlm.evaluation.reporting` v8.0.0 | Source: `reports/v8_0_qualification/v8_0_real_visa_full12_s42.json`_
<!-- AUTO-GENERATED-GATES:END -->

---

## Quickstart & Reproduction

```bash
git clone https://github.com/ASstyles/VISTA-VLM.git
cd VISTA-VLM
git checkout v8.0-complete-system-overhaul
pip install -r requirements.txt
pip install -e ".[dev]"

python -m ruff check .
python -m pytest tests/ -q --cov=vista_vlm
cd studio && npx tsc --noEmit && npm run build && cd ..

python scripts/acquire_datasets.py --audit
python scripts/profile_inference_v8_0.py --device cuda --warmup 50 --runs 200
python scripts/evaluate_v8_0_clip.py
python scripts/run_v8_0_experiments.py
python scripts/generate_v8_0_reports.py
```

## V8.0 Report Suite

[`V8_0_FORENSIC_AUDIT.md`](reports/V8_0_FORENSIC_AUDIT.md) · [`V8_0_ARCHITECTURE.md`](reports/V8_0_ARCHITECTURE.md) · [`V8_0_LEAKAGE_FREE_PROTOCOL.md`](reports/V8_0_LEAKAGE_FREE_PROTOCOL.md) · [`V8_0_MODEL_VERIFICATION.md`](reports/V8_0_MODEL_VERIFICATION.md) · [`V8_0_DATASET_PROVENANCE.md`](reports/V8_0_DATASET_PROVENANCE.md) · [`V8_0_MASK_INTEGRITY.md`](reports/V8_0_MASK_INTEGRITY.md) · [`V8_0_REAL_DATA_QUALIFICATION.md`](reports/V8_0_REAL_DATA_QUALIFICATION.md) · [`V8_0_DETECTION_RESULTS.md`](reports/V8_0_DETECTION_RESULTS.md) · [`V8_0_TINY_DEFECT_LOCALIZATION.md`](reports/V8_0_TINY_DEFECT_LOCALIZATION.md) · [`V8_0_BASELINE_COMPARISON.md`](reports/V8_0_BASELINE_COMPARISON.md) · [`V8_0_ABLATION_STUDY.md`](reports/V8_0_ABLATION_STUDY.md) · [`V8_0_TRAINING_CONVERGENCE.md`](reports/V8_0_TRAINING_CONVERGENCE.md) · [`V8_0_SELECTIVE_RELIABILITY.md`](reports/V8_0_SELECTIVE_RELIABILITY.md) · [`V8_0_INFERENCE_PERFORMANCE.md`](reports/V8_0_INFERENCE_PERFORMANCE.md) · [`V8_0_API_AND_STUDIO_AUDIT.md`](reports/V8_0_API_AND_STUDIO_AUDIT.md) · [`V8_0_SECURITY_AND_SAFETY_AUDIT.md`](reports/V8_0_SECURITY_AND_SAFETY_AUDIT.md) · [`V8_0_RESEARCH_PROVENANCE.md`](reports/V8_0_RESEARCH_PROVENANCE.md) · [`V8_0_RELEASE_GATE_MATRIX.md`](reports/V8_0_RELEASE_GATE_MATRIX.md) · [`V8_0_REPRODUCTION_GUIDE.md`](reports/V8_0_REPRODUCTION_GUIDE.md) · [`V8_0_FINAL_VERIFICATION.md`](reports/V8_0_FINAL_VERIFICATION.md)

Historical V7.x reports are preserved unchanged under `reports/`.

## License

Code is licensed under the MIT License ([LICENSE](LICENSE)). Pretrained `facebook/dinov2-small` follows Apache-2.0; `openai/clip-vit-base-patch16` follows MIT/OpenAI model card terms. Public datasets (VisA: CC BY 4.0) remain under their own licenses and are excluded from Git.
