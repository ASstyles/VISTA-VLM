# VISTA-VLM V7.3 — Forensic Audit Report

**Date:** 2026-12-29  
**Repository:** https://github.com/ASstyles/VISTA-VLM  
**Audited Base Commit (`origin/main`):** `4db70aff0595aea7d72bab8cef3a6d1165f67e08` (Merge pull request #5 from `ASstyles/v7.2-verified-research-industrial-readiness`)  
**Development Branch:** `v7.3-pretrained-dinov2-realdata-accuracy`  
**Audit Scope:** Complete V7.2 implementation, artifacts, dataset catalog, provenance, documentation, hardware, and CI/CD.

---

## 1. Independent Verification of Initial V7.2 Audit Findings

| # | Initial Audit Finding | Verified Status | Evidence & Root Cause |
|---|---|:---:|---|
| 1 | `vista_vlm/models/backbones/dinov2.py` defaults to `pretrained=False` | **CONFIRMED** | `DINOv2Backbone.__init__`, `dinov2_vits14`, and `dinov2_vitb14` all default to `pretrained=False`. `VISTAAnomalyModel.__init__` does not expose or forward a `pretrained` parameter at all. |
| 2 | `_load_pretrained()` is an empty placeholder | **CONFIRMED** | Lines 142–144 of `vista_vlm/models/backbones/dinov2.py`: `def _load_pretrained(self): pass`. |
| 3 | Qualification artifact reports `uninitialized_random_frozen_stub` | **CONFIRMED** | `reports/v7_qualification/v7_2_qualification_report.json` line 16 records `"backbone_weights_status": "uninitialized_random_frozen_stub"`. |
| 4 | Genuine external MVTec AD, VisA, BTAD, and MPDD data are absent | **CONFIRMED** | `data/real/*` contain only `.gitkeep` placeholders. Live URL probes show: MVTec AD old `mydrive.ch` URL returns **HTTP 404** (registration required on `mvtec.com`); **VisA `VisA_20220922.tar` on AWS S3 returns HTTP 200 (1,929,840,640 bytes / 1.80 GB)**; BTAD `dm.infor.uva.es` fails DNS resolution; MPDD URL points to a GitHub webpage (`github.com/stepanje/MPDD`). |
| 5 | V7.2 synthetic benchmark metrics miss targets | **CONFIRMED** | `v7_2_qualification_report.json` reports synthetic-only macro results: Image AUROC `0.9714` (< 0.98), Pixel AUROC `0.9840` (< 0.99), AUPRO `0.8859` (< 0.92), IoU `0.5884` (< 0.68), Dice `0.7351` (< 0.80), FAR `1.39%` (<= 5%). |
| 6 | Warm CPU P95 inference latency is ~914 ms | **CONFIRMED** | `experiments/v7_2/inference_profile.json` reports `v7_2_sdpa_default_threads`: P50 `876.03 ms`, P95 `914.08 ms`, P99 `921.45 ms`, mean `863.21 ms` (1.16 FPS). Separate component profile: backbone mean `634.20 ms` (~79.7% of end-to-end `796.21 ms`, 1.26 FPS). |
| 7 | GPU and TensorRT target performance not established | **CONFIRMED** | No CUDA/ONNX/TensorRT measurements exist. **Host discovery:** This workstation actually contains an **NVIDIA GeForce RTX 2050 (4,096 MiB VRAM, Driver 610.91, CUDA 13.3 UMD)**, though Python 3.14 currently has CPU-only `torch 2.15.0+cpu` and neither `onnx` nor `onnxruntime` is installed. |
| 8 | README and documentation retain V7.1 descriptions | **CONFIRMED** | `README.md` still references V7.1 in the overview, safety notice, "What's New in V7.1", benchmark diagram, quickstart (`git checkout v7.2-verified-research-industrial-readiness`), and steps 5–6. |
| 9 | Final verification report describes PR #5 as open and unmerged | **CONFIRMED** | `reports/V7_2_FINAL_VERIFICATION.md` lines 6 & 9 state PR #5 is `OPEN, unmerged` and `origin/main` is at `24c89b3`. Live GitHub CLI (`gh pr list --state all`) confirms **PR #5 is `MERGED`** as `4db70aff0595aea7d72bab8cef3a6d1165f67e08` on `2026-12-29T05:44:57Z`. |
| 10 | Qualification provenance identifies V7.1 commit `d8599f9` | **CONFIRMED** | `scripts/run_v7_2_qualification.py` calls `git rev-parse HEAD` without checking `git status --porcelain` or separating `evaluation_code_commit` from `model_source_commit`. The qualification run executed before V7.2 changes were committed on top of `d8599f9556350c53107ba9e31b6d24ec68a7c169`. |

---

## 2. Additional Defects Discovered During Full Audit

| ID | Area | Defect | Impact | Remediation Plan |
|---|---|---|---|---|
| **A1** | `scripts/acquire_datasets.py` | MPDD erroneously labeled `"Mobile Phone Defect Dataset"` (correct name: **Metal Parts Defect Dataset**, Jezek et al., 2021). | Factual inaccuracy in provenance metadata & reports. | Fix catalog name, official mirror/archive notes, add resumable downloads, disk-space checks, duplicate/corruption checks, and manifest export. |
| **A2** | `vista_vlm/models/backbones/dinov2.py` | Custom ViT lacks DINOv2 **LayerScale (`gamma`)**, separate `q/k/v` vs fused `qkv` layout, exact HF/Meta state-dict keys, and positional embedding interpolation. Loading official weights with `strict=False` would silently corrupt features. | Architectural incompatibility with official Meta/HF DINOv2 weights. | Wrap official `transformers.Dinov2Model` (`facebook/dinov2-small`, pinned revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`, SHA-256 verified `model.safetensors`) inside a strict adapter preserving VISTA-VLM's exact feature dictionary interface. |
| **A3** | `pyproject.toml` / `requirements.txt` | `transformers`, `huggingface-hub`, and `safetensors` are installed in the dev environment (`5.27.0`, `2.7.0`, `0.8.0`) but omitted from package dependencies. | Clean wheel/CI/Docker installs would fail to load pretrained DINOv2. | Declare `transformers`, `huggingface-hub`, and `safetensors` explicitly in `pyproject.toml` and `requirements.txt`. |
| **A4** | `vista_vlm/models/memory_bank.py` | Hardcodes `"version": "7.2.0"` in `state_dict()`. | Version drift in saved checkpoints. | Import `vista_vlm.__version__`. |
| **A5** | `vista_vlm/training/trainer.py` | No differential backbone/decoder learning rates, no optional partial backbone unfreezing, no gradient accumulation, no backbone provenance in checkpoint metadata. | Limits controlled fine-tuning and 4 GB VRAM safety. | Add `backbone_lr`, `unfreeze_last_n_blocks`, `grad_accum_steps`, safe OOM recovery guidance, and full provenance metadata. |
| **A6** | `vista_vlm/optimization/benchmark.py` | Does not capture RAM/VRAM peak memory or CPU/GPU utilization metrics; no `inference_mode` batch-1 verification helper for ONNX/FP16. | Incomplete Gate E profiling evidence. | Extend profiler with `psutil` RSS, CUDA peak memory/utilization, and preprocessing/API breakdown. |
| **A7** | `vista_vlm/data/btad.py` & `mpdd.py` | Non-deterministic `rng.shuffle` without `val_tuning` / `protocol` standardization. | Inconsistent split protocols across datasets. | Add provenance metadata compatibility checks and document protocol differences clearly. |
| **A8** | `.github/workflows/ci.yml` & `Dockerfile` | CI branch trigger does not include `v7.3-pretrained-dinov2-realdata-accuracy`; Docker image tag is hardcoded `vista-vlm:v7.2.0`. | CI would not trigger on push to V7.3 branch; Docker tag stale. | Update branch list and tag to `v7.3.0`. |
| **A9** | `vista_vlm/data/visa.py` & `scripts/acquire_datasets.py` | Official VisA has **12** categories (`macaroni1`, `macaroni2`), not `11` (`macaroni`); legacy recorded VisA SHA-256 (`8d3ea51f...`) did **not** match AWS S3 (`2eb8690c...`); actual shipped `LICENSE-DATASET` is **CC BY 4.0** (not Custom Amazon License). | Broken real VisA completeness check & inaccurate provenance metadata. | Fixed `VISA_CATEGORIES`, test assertion, SHA-256, and CC BY 4.0 license metadata from primary source. |
| **A10** | `vista_vlm/models/memory_bank.py` & `vista_model.py` | `linear_clamp` saturated pretrained DINOv2 anomaly distances flat at `1.0` (`pix_t = 1.0 -> IoU = 0.0`); raw block concat let Block 12's norm (~4.7× larger) drown out Block 4 edges. | Severe localization degradation on pretrained DINOv2 features. | Defaulted to `calibration_mode="exp_monotonic"` and `memory_l2_normalize=True` (backward-compatible with legacy checkpoints). |
| **A11** | `vista_vlm/models/backbones/clip_vision.py` | CLIP ViT-B/16 verifier & WinCLIP baseline remain randomly initialized custom modules (not pretrained CLIP weights). | Cannot be reported as pretrained multimodal zero-shot evidence. | Disclosed explicitly in Model Card, audit, and final report; WinCLIP excluded from pretrained benchmark claims. |
| **A12** | `vista_vlm/data/transforms.py` | **CRITICAL REAL-DATA BUG:** Official VisA anomaly masks store uint8 **instance/class IDs (`{0, 1, 2, 3, ...}`)**, NOT `{0, 255}`. `VISTATransform` did not binarize `PIL.Image` masks before `TF.to_tensor()`, turning IDs `1..50` into `0.0039..0.196` (`< 0.2`), silently zeroing **nearly 100% of real VisA masks** (e.g., 19/20 in `candle`)! | Every real VisA pixel metric (AUROC/AUPRO/IoU/Dice) would have been invalid. | Binarized `0 < max < 128` `PIL.Image` masks (`m_np > 0`) in `transforms.py` and added regression test `test_vista_transform_preserves_uint8_01_pil_masks`. |

---

## 3. Baseline Repository & Hardware Snapshot

- **Python:** `3.14.3` (CPU PyTorch `2.15.0+cpu`, `transformers 5.27.0`, `huggingface_hub 2.7.0`, `safetensors 0.8.0`)
- **CPU:** 12 logical processors (`Intel64 Family 6 Model 154 Stepping 3, GenuineIntel`)
- **GPU (Hardware Present):** `NVIDIA GeForce RTX 2050` — `4096 MiB` VRAM, Driver `610.91`, CUDA UMD `13.3` (note: current Python 3.14 environment has CPU-only PyTorch wheel)
- **Disk Free Space (`C:`):** `140.1 GB` (`~130.5 GiB`) available
- **Local Tools:** `gh` CLI available, `node`/`npm` available, `docker` NOT installed locally on Windows host (built/smoke-tested via GitHub Actions).
- **Existing Working Tree:** Clean before branch creation. No user changes overwritten.
