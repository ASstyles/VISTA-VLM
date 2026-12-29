# VISTA-VLM V7.3 — Documentation Audit Report

**Date:** 2026-12-29  
**Audit Scope:** `README.md`, `docs/*.md`, `reports/V7_2_FINAL_VERIFICATION.md`, `scripts/acquire_datasets.py`, `.github/workflows/ci.yml`, `Dockerfile`.

---

## 1. Stale & Inaccurate Documentation Findings Resolved

| File | Previous Issue | Resolution Applied |
|---|---|---|
| `README.md` | Referenced V7.1 throughout overview, safety notice, "What's New in V7.1", benchmark diagram, and steps 5–6; quickstart checked out merged V7.2 branch; backbone described as unverified/random without V7.3 pretrained status. | Updated to **V7.3.0**, authentic pretrained `facebook/dinov2-small` (`ed25f3a31f`, SHA-256 verified), `main` installation instructions, honest real-vs-synthetic reporting, and non-safety advisory notice. |
| `reports/V7_2_FINAL_VERIFICATION.md` | Incorrectly described PR #5 as `OPEN, unmerged` and `origin/main` as untouched at `24c89b3`. | Added explicit **Historical Erratum** at top confirming PR #5 merged to `main` as `4db70aff0595aea7d72bab8cef3a6d1165f67e08` (`2026-12-29T05:44:57Z`) while preserving historical text. |
| `docs/MODEL_CARD.md` | Version `7.2.0`; disclosed `pretrained=False` empty stub. | Updated to **V7.3.0** (`V7_3-DOC-CRD-001`), verified pretrained DINOv2 provenance, Apache-2.0 weight license note, optional partial unfreezing, and V7.3 report links. |
| `docs/EVALUATION_PROTOCOL.md` | Version `7.2.0`. | Updated header to **V7.3.0** (`V7_3-DOC-EVL-001`) and referenced V7.3 qualification JSON and provenance schema. |
| `docs/ARCHITECTURE.md` | Stale **V6.0** (`V6-SPEC-ARCH-001`), old parameter count `22,050,432`, old V6.0 scoring weights `0.70/0.30`. | Updated to **V7.3.0** (`V7_3-SPEC-ARCH-001`), official `transformers.Dinov2Model` (`22,056,576` params with LayerScale), unified V7.1–V7.3 scoring weights (`0.40/0.30/0.30`), and `VISTATrainer`. |
| `docs/DATASET_GUIDE.md` | Stale **V5.0** header; referenced old `mvtec_anomaly_detection.tar.xz` unpack without registration notice. | Updated to **V7.3.0**, verified actual VisA `LICENSE-DATASET` (**CC BY 4.0**), accurate license notes for all 4 datasets, live URL audit results, and `scripts/acquire_datasets.py --deep-scan`. |
| `docs/TRAINING_GUIDE.md` | Stale **V5.0** header; old train-before-memory-bank order; omitted `VISTATrainer`, differential LR, and `grad_accum_steps`. | Updated to **V7.3.0** memory-first `VISTATrainer` workflow with 4 GB VRAM-safe configuration. |
| `docs/LIMITATIONS.md` | Stale **V6.0** header; outdated CPU latency `649 ms`. | Updated to **V7.3.0** with measured pretrained CPU P50 `717.61 ms` / P95 `786.14 ms`, RTX 2050 CUDA-wheel note, and preserved non-safety advisory boundary. |
| `scripts/acquire_datasets.py` | Erroneously called MPDD `"Mobile Phone Defect Dataset"`. | Corrected to **`"Metal Parts Defect Dataset (MPDD)"`**, removed dead 404 MVTec URL and unreachable BTAD DNS URL, added safe manual-action instructions. |
| `.github/workflows/ci.yml` | Missing V7.3 branch trigger & pretrained cache step; hardcoded `vista-vlm:v7.2.0` Docker tag. | Added `v7.3-pretrained-dinov2-realdata-accuracy`, pre-fetch step for verified `facebook/dinov2-small`, and updated tag to `vista-vlm:v7.3.0`. |
| `Dockerfile` | Comment referenced `V7.2`. | Updated to `V7.3`. |

---

## 2. Preserved Historical Records

All historical V4, V5, V6, V7.0, V7.1, and V7.2 reports inside `reports/` remain intact for full audit traceability and are not overwritten with V7.3 numbers.
