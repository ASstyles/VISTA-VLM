# VISTA-VLM V7.2 — Forensic Audit & Remediation Plan

**Audit Date:** 2026-12-29  
**Baseline Commit:** `d8599f9` (`v7-research-validation-hardening`, version `7.1.0`)  
**Development Branch:** `v7.2-verified-research-industrial-readiness`  
**Note on `main` Branch:** Local `main` (`e7075c0`) is at V4.0, 9 commits behind `v7-research-validation-hardening` (`d8599f9`, V7.1.0). The V7.2 branch was created from `d8599f9` to preserve all V7.1 engineering and research fixes. No merge to `main` is performed without explicit authorization.

---

## Executive Summary of Audited Defects

| # | Defect | Severity | Confirmed in Code? | Primary Root Cause |
|---|---|:---:|:---:|---|
| 1 | Missing genuine industrial dataset validation | CRITICAL | **YES** | `data/real/` contains only `.gitkeep` files; `acquire_datasets.py` and `manifest_manager.py` reference `data/real/mvtec` while repo directory is `data/real/mvtec_ad`; no official untouched split mode or strict CSV validation. |
| 2 | One-epoch training & missing convergence evidence | CRITICAL | **YES** | `run_v7_qualification.py` (L266) and `run_multi_seed_validation.py` (L116) hardcode `for ep in range(1)` with 3 duplicated training loops across scripts; no early stopping, LR scheduler, best-checkpoint selection, or `val_selection` partition. |
| 3 | Selective prediction ignores `target_risk` | CRITICAL | **YES** | `SelectivePredictor.calibrate_uncertainty_band()` logs `target_risk` without using it to filter candidates; silently relaxes `min_coverage`; picks least-bad unsafe policy instead of returning `NO_VALID_OPERATING_POINT`; mixes risk denominators. |
| 4 | Invalid V7.0 vs V7.1 historical comparison | HIGH | **YES** | `run_v7_qualification.py` L318–319 assigns `cat_eval["VISTA-VLM V7.0"] = vista_res` and L349–350 assigns `bootstrap_cis["VISTA-VLM V7.0"] = boot_ci` (identical objects). |
| 5 | Slow inference performance (~608–628 ms CPU P50) | HIGH | **YES** | Unprofiled eager PyTorch path with manual attention matrix math in `dinov2.py`, Python-loop `torch.cdist` in `memory_bank.py`, full-res decoder convs, and `torch.no_grad()` instead of `torch.inference_mode()`. |
| 6 | README vs JSON release-gate discrepancy | MEDIUM | **YES** | `README.md` reports `Gate C = PARTIAL` while `reports/v7_qualification/v7_qualification_report.json` and `v7_qualification_summary.md` report `Gate C = FAIL`. Stale `"7.0.0"` / `"6.0.0"` version strings exist in `routes.py`, `conformal.py`, `ood.py`, and `memory_bank.py`. |
| 7 | Additional scientific finding: DINOv2 weights | CRITICAL | **YES** | `vista_vlm/models/backbones/dinov2.py` initializes with `pretrained=False` and `_load_pretrained()` is an empty `pass` stub. All features in current V7.0/V7.1 benchmarks are produced by a randomly initialized frozen ViT-S/14 backbone. |

---

## Detailed Defect Analysis

### Defect 1 — Missing Genuine Industrial Dataset Validation

- **Root Cause:** No real industrial datasets (MVTec AD, VisA, BTAD, MPDD) are mounted locally in `data/real/`. All V7.1 benchmarks evaluate procedural synthetic fixtures (`provenance = "procedural_synthetic_benchmark_fixture"`, `is_real = false`).
- **Affected Files & Functions:**
  - `scripts/acquire_datasets.py`: `DATASET_CATALOG["mvtec"]["default_mount_path"]` uses `data/real/mvtec` while repository folder is `data/real/mvtec_ad`. `verify_dataset_presence()` returns `0/0` categories when directory is absent instead of `0/15`. Lacks manifest generation, duplicate detection, and image-mask correspondence auditing.
  - `vista_vlm/data/manifest_manager.py`: `resolve_dataset_root()` does not resolve `mvtec_ad` alias.
  - `vista_vlm/data/mvtec.py`: Only supports `deterministic_4partition`; no explicit `official` protocol mode or 5/6-partition mode (`val_selection`, `val_risk_audit`).
  - `vista_vlm/data/visa.py`: `_load_from_official_csv()` does not validate missing referenced image files, missing masks for anomalous rows, corrupted images, label enum validity, or split enum validity.
- **Current Behavior:** Gate B is `BLOCKED` (honestly reported). Only synthetic fixtures exist.
- **Correct Expected Behavior:** Support official untouched train/test protocol AND multi-partition research protocols distinctly; generate cryptographic manifests with SHA-256 checksums, image/mask counts, correspondence checks, duplicate detection, licensing, version, and acquisition date; strictly separate synthetic regression results from real-data evaluations; keep Gate B `BLOCKED` unless real external archives are actually present and validated.
- **Required Changes:** Enhance `scripts/acquire_datasets.py`, `vista_vlm/data/manifest_manager.py`, `vista_vlm/data/mvtec.py`, and `vista_vlm/data/visa.py`.
- **Regression Tests:** Dataset provenance separation, alias resolution, malformed CSV rejection, missing mask detection, and disjoint partition hash verification.

### Defect 2 — One-Epoch Training & Insufficient Convergence Evidence

- **Root Cause:** Training loops are copy-pasted across three files and capped at 1 epoch in qualification and multi-seed runs.
- **Affected Files & Functions:**
  - `scripts/run_v7_qualification.py`: `train_one_epoch_synthetic()`, line 266 `for ep in range(1)`.
  - `experiments/v7_1/multi_seed/run_multi_seed_validation.py`: line 116 `for ep in range(1)`.
  - `scripts/train_and_calibrate.py`: `train_one_epoch()`.
- **Current Behavior:** Single epoch of synthetic anomaly training without LR scheduling, gradient clipping, early stopping, validation monitoring, or best-checkpoint restoration. No evidence of convergence.
- **Correct Expected Behavior:** Centralized `vista_vlm/training/trainer.py` supporting configurable epochs (default 10–30 budget), AdamW/SGD/Adam, cosine/step/plateau LR scheduling, gradient clipping, mixed precision (where CUDA supports it), deterministic seeding, independent `val_selection` evaluation, early stopping, best-checkpoint saving, resume-from-checkpoint, full per-epoch metric & gradient-norm logging, and overfitting/underfitting/instability diagnostics.
- **Required Changes:** Create `vista_vlm/training/trainer.py` and refactor `scripts/run_v7_qualification.py`, `scripts/train_and_calibrate.py`, and `experiments/v7_1/multi_seed/run_multi_seed_validation.py` to call it.
- **Regression Tests:** Multi-epoch loss decrease/tracking, early stopping trigger, best-checkpoint selection strictly from `val_selection` (not final epoch or test), resume-from-checkpoint state continuity, and test-partition isolation.

### Defect 3 — Selective Prediction Does Not Enforce `target_risk`

- **Root Cause:** `SelectivePredictor.calibrate_uncertainty_band()` in `vista_vlm/calibration/selective.py` ignores `target_risk` during candidate filtering, silently relaxes `min_coverage` when unmet, and falls back to the least-bad unsafe candidate instead of rejecting infeasible operating points.
- **Affected Files & Functions:**
  - `vista_vlm/calibration/selective.py`: `wilson_score_interval()` (hardcodes z only for 0.95/0.99), `calibrate_uncertainty_band()`, `evaluate_false_pass_risk()`, `evaluate_decision()`.
- **Current Behavior (V7.1 Cable Evidence):**
  - `total_samples`: 28
  - `accepted_samples`: 13 (`coverage = 0.4643`)
  - `defective_accepted`: 9
  - `false_passes`: 3
  - `observed_false_pass_rate`: `0.3333` (33.33%)
  - `false_pass_exact_upper_bound_95`: `0.6551` (65.51%)
  - `delta`: `0.0383`
  - Despite failing both `target_risk=0.01` and `min_coverage=0.50`, V7.1 returned a candidate delta and treated the operating point as valid.
- **Correct Expected Behavior:**
  - Explicit definitions and separate denominators for false-pass rate (`false_passes / defective_accepted`), defect escape rate (`false_passes / total_defective`), false-alarm rate (`false_alarms / normal_accepted`), and selective risk (`(false_passes + false_alarms) / accepted_samples`).
  - `target_risk` (and optional `max_false_alarm_rate`) actively filter eligible candidates, supporting both exact one-sided Clopper-Pearson upper confidence bound mode (strict certification) and empirical mode (explicitly marked `UNVERIFIED_BOUND` when `n_def` is insufficient).
  - Never silently relax `min_coverage` or `target_risk`. Return `NO_VALID_OPERATING_POINT` and fail closed to `HUMAN_REVIEW_REQUIRED` / `HUMAN_REVIEW` when no feasible policy exists.
  - Independent policy-risk audit method (`audit_policy()`) + SHA-256 verified `save_policy()` / `load_policy()`.
  - Input validation rejecting non-finite scores, invalid thresholds, invalid confidence/risk/coverage parameters, and single-class tuning sets.
- **Regression Tests:** Zero/multiple false passes, zero accepted samples, zero accepted defectives, `NO_VALID_OPERATING_POINT`, all accepted, all abstained, insufficient sample size (<299 for 95% 1% bound), single-class tuning, non-finite scores, negative thresholds, and policy serialization/tamper rejection.

### Defect 4 — Invalid V7.0 vs V7.1 Historical Comparison

- **Root Cause:** `scripts/run_v7_qualification.py` lines 318–319 assign `cat_eval["VISTA-VLM V7.0"] = vista_res` and lines 349–350 assign `bootstrap_cis["VISTA-VLM V7.0"] = boot_ci`, comparing V7.1 against itself.
- **Historical Ground Truth in Git:** Commit `aa36918` (`version 7.0.0`, timestamp `2026-11-12T00:00:32Z`) contains the real V7.0 code and archived report:
  - V7.0 scoring: linear clamped `cal_mem_score`, `global_head_weight=0.20`, training executed **before** memory-bank fitting.
  - V7.0 archived Track 1 macro metrics (`aa36918:reports/v7_qualification/v7_qualification_summary.md`): Image AUROC `0.9305 ± 0.0935`, Pixel AUROC `0.9860 ± 0.0239`, AUPRO `0.8977 ± 0.1703`, IoU `0.5649`, Dice `0.7174`, FAR `0.00%`, Bootstrap Image AUROC `0.8780 [0.8214, 0.9229]`.
- **Correct Expected Behavior:** Separate authentic V7.0 baseline execution (reconstructed from commit `aa36918` lifecycle and scoring config) vs V7.2/V7.1, recording distinct commit refs, configs, model identities, and checkpoint SHA-256 hashes. Reject duplicate result references via regression test.

### Defect 5 — Slow Inference Latency (~608–628 ms CPU P50)

- **Root Cause:** Confirmed CPU measurements in V7.1 report: Bottle `607.94 ms`, Cable `628.49 ms`, Capsule `612.36 ms`, Leather `617.52 ms`, Tile `617.19 ms`, Candle `618.33 ms`. Target is `< 100 ms` on qualified target hardware.
- **Suspected Bottlenecks (to be profiled component-by-component):**
  1. `DINOv2Backbone` manual `(q @ k.T) * scale` attention instead of `torch.nn.functional.scaled_dot_product_attention`.
  2. `NominalMemoryBank.compute_distance_map` Python loop calling `torch.cdist(p_b, mem, p=2.0)` on `[1369, 768]` × `[1500, 768]` every forward pass.
  3. `ProgressiveSegmentationDecoder` running GroupNorm + SE ConvBlocks at 296×296 and 518×518.
  4. `torch.no_grad()` instead of `torch.inference_mode()`.
  5. Preprocessing & CPU thread settings.
- **Correct Expected Behavior:** Fine-grained per-component profiling script measuring preprocessing, backbone, memory lookup, fusion, decoder, scoring, and postprocessing separately; benchmark controlled optimizations and retain only those preserving accuracy (verified against reference model output parity). Report cold-start vs warm P50/P95/P99 latency, FPS, memory, and exact hardware honestly.

### Defect 6 — README vs Machine-Generated Release Gates

- **Root Cause:** Manual transcription in `README.md` reported `Gate C = PARTIAL`, contradicting machine-generated JSON (`Gate C = FAIL`). Additionally, `vista_vlm/api/routes.py` returned `"7.0.0"` on `/health/ready` and `/model/info` while `/health` returned `"7.1.0"`, and `conformal.py` / `memory_bank.py` / `ood.py` hardcoded stale versions.
- **Correct Expected Behavior:** Single machine-readable qualification JSON as the sole source of truth. Automated `vista_vlm/evaluation/report_generator.py` renders `reports/V7_2_QUALIFICATION_REPORT.md`, `reports/V7_2_RELEASE_GATE_MATRIX.md`, and the README qualification table block directly from JSON. Align package version strings to `7.2.0`.

### Defect 7 — Randomly Initialized DINOv2 Backbone (Newly Discovered)

- **Root Cause:** `vista_vlm/models/backbones/dinov2.py` sets `pretrained: bool = False` by default and `_load_pretrained(self)` is an empty `pass` stub. No pretrained DINOv2 weights are loaded in V7.0 or V7.1.
- **Impact:** On synthetic fixtures with crisp geometric/color contrast, random frozen ViT projections still act as effective patch descriptors (analogous to random-projection Johnson-Lindenstrauss embeddings). On real industrial photographs with subtle semantic defects, pretrained DINOv2 weights are essential for target performance (`Image AUROC >= 0.98`, `Pixel AUROC >= 0.99`).
- **Action:** Document transparently in all V7.2 reports and model card; support loading local pretrained weights via explicit checkpoint hook/parameter without fabricating or silently bypassing missing downloads.

---

## Verification Plan & Baseline Reproduction

- V7.1 baseline reproduced from `reports/v7_qualification/v7_qualification_report.json`:
  - `V7.0 == V7.1` identical across all 6 categories: **Confirmed (`True`)**
  - `bootstrap_cis["V7.0"] == bootstrap_cis["V7.1"]`: **Confirmed (`True`)**
  - Cable selective risk: `3/9 = 33.33%`, exact 95% upper bound `65.51%`, coverage `46.43%`, delta `0.0383`: **Confirmed**
  - Track 1 V7.1 Macro: Img AUROC `0.9618 ± 0.0936`, Pix AUROC `0.9874 ± 0.0212`, AUPRO `0.8938 ± 0.1758`, IoU `0.5783`, Dice `0.7258`, FAR `0.00%`: **Confirmed**
- Toolchain on audit host: Python `3.14.3`, PyTorch `2.15.0+cpu` (CUDA unavailable), Node `v24.14.1`, npm `11.11.0`. `ruff` and `docker` are not installed locally (CI runs both on GitHub Actions; local unavailability documented honestly).
