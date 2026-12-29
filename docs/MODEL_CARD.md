# VISTA-VLM V7.3 Model Card

**Document ID:** `V7_3-DOC-CRD-001`  
**Version:** 7.3.0  
**Status:** RESEARCH DEVELOPMENT (NOT INDUSTRIALLY CERTIFIED)  
**Date:** 2026-12-29  

---

## Model Details
- **Model Name**: VISTA-VLM (Vision Intelligence through Spatial and Textual Alignment)
- **Version**: 7.3.0
- **Model Type**: Industrial Visual Anomaly Detection, Dense Spatial Localization, and Risk-Constrained Selective Inspection System
- **Primary Visual Backbone**: Official **pretrained DINOv2 ViT-S/14** (`facebook/dinov2-small`, pinned revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`, `model.safetensors` SHA-256 `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`, `22,056,576` parameters, `518 × 518` resolution, `37 × 37` patch grid, 384 dim, blocks 4, 8, 12, SDPA attention, `trust_remote_code=False`).
  - Defaults to `pretrained=True` with **no silent random fallback**. Missing/corrupted checkpoints raise `PretrainedWeightsError`.
  - Random initialization (`pretrained=False`) is restricted strictly to isolated unit tests and tagged `uninitialized_random_test_only`.
  - _Historical note_: V7.0–V7.2 artifacts used an uninitialized random frozen ViT stub (`uninitialized_random_frozen_stub`). Do not compare V7.3 pretrained features to V7.0–V7.2 without marking the backbone difference.
- **Spatial Memory Guide**: Nominal Memory Bank (`M = 1,500` prototypes via Approximate Greedy k-Center, `k = 3`, reference-calibrated residual fusion `w_mem = 0.65`).
- **Unified Image Scoring**: Shared `compute_image_anomaly_score()` used identically across training, validation, conformal calibration, and inference (`w_mem=0.40`, `w_spatial=0.30`, `w_head=0.30`, `top_k_ratio=0.005`).
- **Trainable Components**: Global-Local FiLM fusion, progressive SE-attention segmentation decoder with lateral skips, deep supervision heads, and global classification head. Optional partial backbone unfreezing supported via `unfreeze_last_n_blocks` and differential `backbone_lr`.
- **Training Engine**: Centralized `vista_vlm/training/trainer.py` (`VISTATrainer`) with memory-first initialization, gradient accumulation (`grad_accum_steps`), cosine/step/plateau LR scheduling, gradient clipping, early stopping, and best-checkpoint restoration strictly from disjoint `val_selection`.
- **Language Verifier**: Frozen CLIP ViT-B/16 ROI crop interpretation (cached prompt ensembles).
- **License**: MIT License (code only; pretrained weights follow Meta's Apache-2.0 DINOv2 license and public datasets carry separate non-commercial research licenses).

---

## Intended Use & Safety Classification
- **Classification**: **Non-Safety-Related Advisory Quality Inspection Software**.
- **Certification Status**: No Safety Integrity Level (SIL under IEC 61508) or Performance Level (PL under ISO 13849-1) is claimed or implied.
- **Prohibited Use**: Must never serve as a primary safety interlock, emergency-stop mechanism, or human-hazard protective guard.
- **Fail-Closed Operational States**:
  - `NORMAL` → `ACCEPT`
  - `ANOMALY_DETECTED` → `REJECT`
  - `UNCERTAIN` → `HUMAN_REVIEW`
  - `OOD` → `QUARANTINE`
  - `IMAGE_QUALITY_FAILURE` → `HOLD`
  - `NO_VALID_OPERATING_POINT` / `INSUFFICIENT_DATA` → `HUMAN_REVIEW_REQUIRED` → `HUMAN_REVIEW`

---

## Statistical Reliability & Limitations
- **Conformal Calibration**: Finite-sample Split Conformal Prediction (`k = ceil((n+1)(1-alpha))`) rejecting insufficient `n` with `InsufficientSampleSizeError`, plus SHA-256 verification on load.
- **OOD Detection**: Ledoit-Wolf shrinkage covariance Mahalanobis distance with fail-closed rejection on uncalibrated categories.
- **Selective Prediction (V7.2)**: Actively enforces `target_risk` and `min_coverage` without silent relaxation. Returns `NO_VALID_OPERATING_POINT` when infeasible. Requires at least **299 zero-failure accepted defective samples** (`N_def_accepted >= 299`) on an independent real-data audit partition for the exact one-sided 95% Clopper-Pearson upper bound to fall below 1%.
- **Hardware Latency Note**: Warm CPU P50/P95 at `518 × 518` is ~787–914 ms (above the 100 ms pilot target). GPU/TensorRT or optimized runtime hardware is required for Gate E.

---

## Authoritative Qualification Gates
Qualification gates are **NOT** manually duplicated in this model card. Always consult the machine-generated source of truth:
- [`reports/V7_2_RELEASE_GATE_MATRIX.md`](../reports/V7_2_RELEASE_GATE_MATRIX.md)
- [`reports/V7_2_QUALIFICATION_REPORT.md`](../reports/V7_2_QUALIFICATION_REPORT.md)
- [`reports/v7_qualification/v7_2_qualification_report.json`](../reports/v7_qualification/v7_2_qualification_report.json)
