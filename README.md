# VISTA-VLM V7.4: Vision Intelligence through Spatial and Textual Alignment

[![CI](https://github.com/ASstyles/VISTA-VLM/actions/workflows/ci.yml/badge.svg)](https://github.com/ASstyles/VISTA-VLM/actions)
[![Version](https://img.shields.io/badge/version-7.4.0-blue.svg)](https://github.com/ASstyles/VISTA-VLM)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.14-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Safety: Advisory Only](https://img.shields.io/badge/Safety-Non--Safety%20Advisory%20Only-yellow.svg)](docs/SAFETY_OPERATIONS.md)

An end-to-end industrial visual anomaly detection, dense localization, and multimodal verification framework. **VISTA-VLM V7.4** pairs SHA-256-verified **pretrained DINOv2 ViT-S/14** (`facebook/dinov2-small`) with SHA-256-verified **pretrained CLIP ViT-B/16** (`openai/clip-vit-base-patch16`, lazy-loaded), multi-scale L2-normalized `[4, 8, 12]` coreset memory scoring, an authoritative hierarchical-bootstrap reporting pipeline (`vista_vlm/evaluation/reporting.py`), canonical binary mask preprocessing, split-conformal calibration, exact Clopper-Pearson selective-risk gating, hardened FastAPI endpoints, and a schema-aligned React/TypeScript Studio.

> [!CAUTION]
> **Functional Safety Mandate**: VISTA-VLM V7.4 is strictly **non-safety-related advisory quality inspection software**. No SIL (IEC 61508) or PL (ISO 13849-1) certification is claimed or implied. It must **NEVER** replace E-Stops, light curtains, or certified safety interlocks. See [`docs/SAFETY_OPERATIONS.md`](docs/SAFETY_OPERATIONS.md).

---

## What's New in V7.4

- **Authentic Pretrained CLIP ViT-B/16 (`PretrainedCLIPModel`)**: Replaced V7.3's randomly initialized custom encoders and ASCII tokenizer with verified official `openai/clip-vit-base-patch16` (`rev=57c216476e`, SHA-256 `ec89c7b09c74...`, `398/398` tensors loaded, `0` missing/unexpected keys, official `CLIPTokenizer`, lazy-loaded, no silent random fallback). Evaluated on **360 real VisA images** across all 12 categories (Template A macro AUROC **`0.7078`**, Template B `0.5167`, zero-shot 12-cat accuracy **`49.72%`**).
- **Authoritative Scientific Reporting Pipeline (`vista_vlm/evaluation/reporting.py`)**: Fixes V7.3's Gate B contradiction and pooled-vs-macro bootstrap conflation with strict schema validation, **1,000-resample hierarchical category-stratified bootstrap**, paired model comparisons (Wilcoxon + paired bootstrap delta CI), sample-weighted metrics, and deterministic Gate A–G recomputation.
- **Full 12-Category Real VisA Qualification (5 Seeds, RTX 2050 GPU)**: Evaluated **`1,730` untouched real test images** across **all 12/12 VisA categories** (`official_visa_split_csv`, `CC BY 4.0` reconciled). Macro FAR dropped from `18.33%` (V7.3 pilot) to **`4.81%`** (clears `<= 5%` target); 5-seed (`42–46`) stability **`0.9407 ± 0.0020`** Image AUROC / **`0.9830 ± 0.0002`** Pixel AUROC. Beats PatchCore on all 4 localization metrics (`+0.0249` Pix AUROC, `+0.0324` AUPRO, `+0.0379` IoU, `+0.0353` Dice) and PaDiM on **`12/12` categories** (`p = 0.000488`).
- **RTX 2050 GPU Execution & Profiling**: Built isolated Python 3.12 CUDA 12.4 environment (`.venv-cuda`, `torch 2.6.0+cu124`). Measured **50-warmup / 200-iter** `sdpa_fp16_autocast` (`237.02 ms` P50, `249.66 ms` P95, `4.32 FPS`, `186.02 MB` VRAM, `cos=1.000000`, **`3.50×`** faster than `eager_fp32`). CPU `sdpa_fp32` improved to `630.60 ms` P50 / `663.88 ms` P95 (`-15.6%` P95 vs V7.3).
- **Canonical Mask Integrity & Training Fixes**: Added `canonicalize_binary_mask()` covering PIL (`L`, `1`, `P`, `I`, `I;16`, `RGB`, `RGBA`), NumPy, and PyTorch tensors including instance IDs `>= 128`. Fixed **Transformers 5.x offline `.train()` kernel-fetch bug** and **CUDA AMP `BCELoss` crash**; verified 5-epoch frozen (`310.48 MB`) and last-2-blocks fine-tuning (`412.49 MB`) on RTX 2050.
- **License & Path Reconciliation**: Reconciled VisA manifest against shipped `LICENSE-DATASET` (**CC BY 4.0**, SHA-256 `9e5f1b3c...`) and replaced machine-specific absolute paths with portable POSIX relative paths.
- **API, Studio & Docker Hardening**: Aligned `studio/src/types.ts` with Pydantic schemas, fixed **9 TypeScript null-safety errors**, replaced certification overclaims with advisory labels, explicitly flagged offline demo fallbacks, exposed live provenance & `/datasets/status`, added writable `HF_HOME` to `Dockerfile`, and enforced `tsc --noEmit` in CI.

---

## Full 12-Category Real VisA Benchmark (`official_visa_split_csv`, `N=1,730` Test Images)

| Model (Verified Pretrained DINOv2) | Image AUROC | Pixel AUROC | AUPRO | IoU | Dice | FAR |
|---|---:|---:|---:|---:|---:|---:|
| **PaDiM** (`[4]`, `d=100`) | 0.7299 | 0.9351 | 0.7085 | 0.0871 | 0.1493 | 62.31% |
| **PatchCore** (`[4,8]`, `1500cs`) | **0.9426** | 0.9575 | 0.8761 | 0.2362 | 0.3664 | **2.87%** |
| **VISTA-VLM V7.4** (`[4,8,12]`, `4000cs`, `σ=8`) | 0.9409 | **0.9824** | **0.9085** | **0.2741** | **0.4017** | 4.81% |

Full per-category metrics, 5-seed results, defect-size stratification, and figures: [`reports/V7_4_REAL_DATA_QUALIFICATION.md`](reports/V7_4_REAL_DATA_QUALIFICATION.md).

---

## Release Gate Matrix (V7.4)

| Gate | Acceptance Requirement | Status | Summary Evidence |
|---|---|:---:|---|
| **Gate A** | Engineering, tests, CI & packaging | `PASS` | Ruff 0 errors, `177/177` pytest passed, Studio `tsc && build` clean, `7.4.0` wheel/sdist built. |
| **Gate B** | Real industrial dataset validation | `PARTIAL` | VisA `12/12` (`10,821` imgs, `CC BY 4.0`) verified. MVTec/BTAD/MPDD unacquired. |
| **Gate C** | Real-data detection & localization | `FAIL` | FAR `4.81% <= 5%` PASS; Img `0.9409`, Pix `0.9824`, AUPRO `0.9085`, IoU `0.2741`, Dice `0.4017` below frozen targets. |
| **Gate D** | Independent selective-risk validation | `FAIL` | `12/12` `NO_VALID_OPERATING_POINT` under strict 95% Clopper-Pearson `<1%` UB (`N>=299` needed). |
| **Gate E** | Inference latency (`<100 ms` P95) | `FAIL` | RTX 2050 `sdpa_fp16_autocast` P95 `249.66 ms`; CPU P95 `663.88 ms`. |
| **Gate F** | Physical industrial pilot | `BLOCKED` | Requires physical site camera/PLC deployment and shadow-mode validation. |
| **Gate G** | Functional safety boundary | `RESTRICTED_ADVISORY_ONLY` | Non-safety advisory software; no SIL/PL certification claimed. |

---

## Quickstart & Reproduction

```bash
git clone https://github.com/ASstyles/VISTA-VLM.git
cd VISTA-VLM
pip install -r requirements.txt
pip install -e .

# Lint, tests & frontend build
python -m ruff check .
python -m pytest tests/ -q
cd studio && npx tsc --noEmit && npm run build && cd ..

# Dataset audit & real VisA acquisition
python scripts/acquire_datasets.py --audit
python scripts/acquire_datasets.py --download visa

# Real-data CLIP eval, profiling & full 12-category VisA qualification
python scripts/evaluate_clip_multimodal.py
python scripts/profile_inference_v7_4.py --device cuda --warmup 50 --runs 200
python scripts/run_v7_4_visa_qualification.py
```

## V7.4 Documentation & Report Suite

[`V7_4_FORENSIC_AUDIT.md`](reports/V7_4_FORENSIC_AUDIT.md) · [`V7_4_PRETRAINED_BACKBONE_VERIFICATION.md`](reports/V7_4_PRETRAINED_BACKBONE_VERIFICATION.md) · [`V7_4_DATASET_PROVENANCE.md`](reports/V7_4_DATASET_PROVENANCE.md) · [`V7_4_MASK_INTEGRITY_REPORT.md`](reports/V7_4_MASK_INTEGRITY_REPORT.md) · [`V7_4_REAL_DATA_QUALIFICATION.md`](reports/V7_4_REAL_DATA_QUALIFICATION.md) · [`V7_4_DETECTION_ACCURACY.md`](reports/V7_4_DETECTION_ACCURACY.md) · [`V7_4_LOCALIZATION_STUDY.md`](reports/V7_4_LOCALIZATION_STUDY.md) · [`V7_4_MULTIMODAL_VERIFICATION.md`](reports/V7_4_MULTIMODAL_VERIFICATION.md) · [`V7_4_ABLATION_STUDY.md`](reports/V7_4_ABLATION_STUDY.md) · [`V7_4_TRAINING_CONVERGENCE.md`](reports/V7_4_TRAINING_CONVERGENCE.md) · [`V7_4_SELECTIVE_RELIABILITY.md`](reports/V7_4_SELECTIVE_RELIABILITY.md) · [`V7_4_INFERENCE_PERFORMANCE.md`](reports/V7_4_INFERENCE_PERFORMANCE.md) · [`V7_4_RESEARCH_PROVENANCE.md`](reports/V7_4_RESEARCH_PROVENANCE.md) · [`V7_4_API_AND_STUDIO_AUDIT.md`](reports/V7_4_API_AND_STUDIO_AUDIT.md) · [`V7_4_SECURITY_AND_SAFETY_AUDIT.md`](reports/V7_4_SECURITY_AND_SAFETY_AUDIT.md) · [`V7_4_RELEASE_GATE_MATRIX.md`](reports/V7_4_RELEASE_GATE_MATRIX.md) · [`V7_4_FINAL_VERIFICATION.md`](reports/V7_4_FINAL_VERIFICATION.md)

## License

Code is licensed under the MIT License ([LICENSE](LICENSE)). Pretrained `facebook/dinov2-small` weights follow Apache-2.0; `openai/clip-vit-base-patch16` follows MIT/OpenAI model card terms. Public datasets remain under their own licenses (VisA: CC BY 4.0) and are never committed to Git.
