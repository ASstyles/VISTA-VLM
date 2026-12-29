# VISTA-VLM V7.3: Vision Intelligence through Spatial and Textual Alignment

[![CI](https://github.com/ASstyles/VISTA-VLM/actions/workflows/ci.yml/badge.svg)](https://github.com/ASstyles/VISTA-VLM/actions)
[![Version](https://img.shields.io/badge/version-7.3.0-blue.svg)](https://github.com/ASstyles/VISTA-VLM)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.14-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Safety: Advisory Only](https://img.shields.io/badge/Safety-Non--Safety%20Advisory%20Only-yellow.svg)](docs/SAFETY_OPERATIONS.md)

An end-to-end industrial visual anomaly detection, dense localization, and multimodal interpretation framework. **VISTA-VLM V7.3** integrates an authentic, SHA-256-verified **pretrained DINOv2 ViT-S/14** backbone (`facebook/dinov2-small`, pinned revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`), **per-block L2-normalized** multi-scale nominal coreset memory bank with **smooth monotonic exponential calibration** (`exp_monotonic`), **Global-Local FiLM** conditioning, progressive **Squeeze-and-Excitation (SE)** segmentation decoder with lateral skips, unified `compute_image_anomaly_score()` lifecycle, split-conformal finite-sample calibration, Ledoit-Wolf Mahalanobis OOD detection, and risk-constrained selective human escalation (`ACCEPT`, `REJECT`, `HOLD`, `QUARANTINE`, `HUMAN_REVIEW`).

> [!CAUTION]
> **Functional Safety Mandate**: VISTA-VLM V7.3 is classified strictly as **non-safety-related advisory quality inspection software**. No Safety Integrity Level (SIL under IEC 61508) or Performance Level (PL under ISO 13849-1) certification is claimed or implied. VISTA-VLM must **NEVER** serve as the primary protective measure against machinery hazards or be wired into emergency-stop (E-Stop) loops, light curtains, or safety interlocks without independent, certified hardware controllers. See [`docs/SAFETY_OPERATIONS.md`](docs/SAFETY_OPERATIONS.md).

---

## What's New in V7.3

- **Authentic Pretrained DINOv2 ViT-S/14 (`PretrainedDINOv2Backbone`)**: Replaced V7.2's empty `_load_pretrained()` random stub with a strict adapter wrapping `transformers.Dinov2Model` (`facebook/dinov2-small`, rev `ed25f3a31f`, `model.safetensors` SHA-256 `ae1e99fc...`, `22,056,576` params, `trust_remote_code=False`, 0 missing/unexpected keys, `cos >= 1.00000` parity vs eager reference). Defaults to `pretrained=True` with **no silent random fallback**.
- **Genuine Real Industrial Dataset Acquired & Verified (VisA)**: Downloaded and deep-scanned official Amazon Science **`VisA_20220922`** (`12/12` categories, `10,821` real images, `1,200` masks, `0` corrupt/missing, `CC BY 4.0`, official `split_csv/1cls.csv`). Fixed three real-data defects: VisA 12 vs 11 categories, wrong legacy SHA-256/license metadata, and a critical silent mask-zeroing bug in `transforms.py` for uint8 instance-ID PNG masks.
- **Memory Calibration & Multi-Scale Normalization Fixes**: Diagnosed `linear_clamp` saturation collapse on pretrained DINOv2 distances (`IoU 0.0000 -> 0.2846`) and Block 12 norm dominance (`blocks_4_8_l2norm`: `AUPRO 0.9937`, `IoU 0.3559`, `Dice 0.5250` on synthetic `bottle` ablation). Defaulted to `calibration_mode="exp_monotonic"` and `memory_l2_normalize=True`.
- **Pretrained Inference Optimization**: Verified `sdpa` attention cuts pretrained DINOv2 CPU P50 by **38.44%** vs eager (`1165.65 -> 717.61 ms`) and P95 by **14.0%** vs V7.2 (`914.08 -> 786.14 ms`) with exact numerical parity (`cos = 1.000001`). Rejected deprecated CPU dynamic INT8 quantization after measuring memory bloat and score drift.
- **Immutable 24-Field Research Provenance**: Replaced V7.2's ambiguous `source_commit` with `vista_vlm/utils/provenance.py`, separating model commit, evaluation commit, backbone revision/SHA-256, dataset manifest hash, calibration hash, and `git_dirty`/`is_provisional`.
- **Resource-Safe Training Upgrades**: Added differential `backbone_lr`, optional `unfreeze_last_n_blocks`, and `grad_accum_steps` to `VISTATrainer` for 4 GB VRAM and CPU environments.
- **Transparency Disclosure**: `vista_vlm/models/backbones/clip_vision.py` (CLIP verifier / WinCLIP baseline) remains randomly initialized in V7.3; only DINOv2 is pretrained.

---

## Qualification Gate Status Matrix (V7.3)

| Gate | Acceptance Requirement | Status | Measured Evidence |
|---|---|:---:|---|
| **Gate A** | Engineering, tests, packaging & CI | `PASS` | Ruff 0 errors, Studio build clean, DINOv2 verification `7/7`, provenance/datasets `10/10`, full suite verified (see [V7_3_FINAL_VERIFICATION.md](reports/V7_3_FINAL_VERIFICATION.md)). |
| **Gate B** | Genuine industrial dataset validation | `PARTIAL` | VisA (`12/12`, `10,821` imgs, `CC BY 4.0`, SHA-256 `2eb8690c...`) verified. MVTec AD (reg required), BTAD (DNS fail), MPDD (manual GitHub download) remain unacquired. |
| **Gate C** | Detection & localization on real data | `FAIL` | Real VisA 3-cat pilot (`candle`, `capsules`, `pcb1`, `N_train=30`, provisional): **AUPRO `0.9430 >= 0.92`**, Image AUROC `0.8933` (`<0.98`), Pixel AUROC `0.9803` (`<0.99`), IoU `0.1963` (`<0.68`), Dice `0.3249` (`<0.80`), FAR `18.33%` (`>5%`). |
| **Gate D** | Independent selective-risk validation | `FAIL` | `NO_VALID_OPERATING_POINT` on `candle`/`capsules`; `pcb1` `0/20` FP (`ub95=13.91%`, requires `N>=299`). |
| **Gate E** | Inference latency (`<100 ms` P95 target HW) | `FAIL` | CPU pretrained SDPA warm P50 `717.61 ms`, P95 `786.14 ms` (`1.38 FPS`). GPU/ONNX/TensorRT `NOT RUN`. |
| **Gate F** | Physical industrial pilot | `BLOCKED` | Requires physical site camera/PLC deployment and shadow-mode validation. |
| **Gate G** | Functional safety boundary | `RESTRICTED_ADVISORY_ONLY` | Non-safety-related advisory software. No SIL/PL certification claimed. |

_Note: Historical PR #5 (V7.2) was merged into `main` as `4db70aff0595aea7d72bab8cef3a6d1165f67e08`._

---

## Real VisA Pilot Summary (`official_visa_split_csv`, `is_real=true`, Provisional)

| Model (Verified Pretrained DINOv2) | Image AUROC | Pixel AUROC | AUPRO | IoU | Dice | FAR |
|---|---:|---:|---:|---:|---:|---:|
| PaDiM | 0.6592 | 0.9253 | 0.7325 | 0.0265 | 0.0514 | 68.33% |
| PatchCore | **0.8983** | 0.9687 | **0.9443** | 0.1952 | **0.3258** | 28.33% |
| **VISTA-VLM V7.3 (2 ep, N=30)** | 0.8933 | **0.9803** | 0.9430 | **0.1963** | 0.3249 | **18.33%** |

Full per-category and defect-size-stratified breakdown: [`reports/V7_3_DETECTION_ACCURACY.md`](reports/V7_3_DETECTION_ACCURACY.md).

---

## Quickstart & Reproduction

### 1. Installation (Latest `main` Release)
```bash
git clone https://github.com/ASstyles/VISTA-VLM.git
cd VISTA-VLM
pip install -r requirements.txt
pip install -e .
```

### 2. Verify Pretrained DINOv2 & Run Tests
```bash
python -m pytest tests/test_dinov2_pretrained.py -v
python -m pytest tests/ -v
```

### 3. Acquire & Audit Official Datasets (VisA Public; MVTec/BTAD/MPDD Manual)
```bash
python scripts/acquire_datasets.py --audit
python scripts/acquire_datasets.py --download visa
python scripts/acquire_datasets.py --deep-scan visa
```

### 4. Profile Pretrained Inference & Run V7.3 Qualification
```bash
python scripts/profile_inference_v7_3.py
python scripts/run_v7_3_qualification.py --mode real_visa --categories candle,capsules,pcb1 --epochs 2 --seed 42 --max-train 30 --max-cal 24 --max-tune 24 --max-test 40
```

### 5. Launch Production Studio Dashboard
```bash
uvicorn vista_vlm.api.app:app --host 0.0.0.0 --port 8000
cd studio && npm install && npm run build && npm run preview
```

---

## Technical Documentation & V7.3 Reports

- **V7.3 Qualification Suite**: [`V7_3_FORENSIC_AUDIT.md`](reports/V7_3_FORENSIC_AUDIT.md) · [`V7_3_DINOV2_PRETRAINED_VERIFICATION.md`](reports/V7_3_DINOV2_PRETRAINED_VERIFICATION.md) · [`V7_3_REAL_DATA_QUALIFICATION.md`](reports/V7_3_REAL_DATA_QUALIFICATION.md) · [`V7_3_DETECTION_ACCURACY.md`](reports/V7_3_DETECTION_ACCURACY.md) · [`V7_3_ABLATION_STUDY.md`](reports/V7_3_ABLATION_STUDY.md) · [`V7_3_INFERENCE_PERFORMANCE.md`](reports/V7_3_INFERENCE_PERFORMANCE.md) · [`V7_3_RESEARCH_PROVENANCE.md`](reports/V7_3_RESEARCH_PROVENANCE.md) · [`V7_3_DOCUMENTATION_AUDIT.md`](reports/V7_3_DOCUMENTATION_AUDIT.md) · [`V7_3_RELEASE_GATE_MATRIX.md`](reports/V7_3_RELEASE_GATE_MATRIX.md) · [`V7_3_FINAL_VERIFICATION.md`](reports/V7_3_FINAL_VERIFICATION.md)
- **Engineering Manuals**: [`ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`MODEL_CARD.md`](docs/MODEL_CARD.md) · [`EVALUATION_PROTOCOL.md`](docs/EVALUATION_PROTOCOL.md) · [`DATASET_GUIDE.md`](docs/DATASET_GUIDE.md) · [`TRAINING_GUIDE.md`](docs/TRAINING_GUIDE.md) · [`LIMITATIONS.md`](docs/LIMITATIONS.md) · [`SAFETY_OPERATIONS.md`](docs/SAFETY_OPERATIONS.md)

---

## License

This repository's code is licensed under the MIT License ([LICENSE](LICENSE)). Pretrained `facebook/dinov2-small` weights follow Meta's Apache-2.0 license. Public datasets (`MVTec AD`, `VisA`, `BTAD`, `MPDD`) remain subject to their own licenses and are never committed to Git.
