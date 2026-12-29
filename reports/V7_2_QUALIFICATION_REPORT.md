# VISTA-VLM V7.2 — Authoritative Qualification Report

This report is **auto-generated** from `reports/v7_qualification/v7_2_qualification_report.json` by `vista_vlm/evaluation/report_generator.py`. No metrics are manually transcribed.

## 1. Execution Provenance & Reproducibility Metadata

| Field | Value |
|---|---|
| Version | `7.2.0` |
| Source Commit | `d8599f9556350c53107ba9e31b6d24ec68a7c169` |
| Config SHA-256 | `503d96e262236fd3bf52ff09363fde35cfd09a8be1c2370dfb04d275cb5f0c4e` |
| Dataset Provenance | `procedural_synthetic_benchmark_fixture` (`is_real=False`) |
| Evaluation Protocol | `deterministic_5partition_disjoint_val_selection` |
| Seed | `42` |
| Timestamp | `2026-12-29T11:12:36Z` |
| Device / Hardware | `cpu` (Intel64 Family 6 Model 154 Stepping 3, GenuineIntel (12 threads, CUDA=False)) |
| Python / PyTorch | `3.14.3` / `2.15.0+cpu` |
| Backbone Weights | `uninitialized_random_frozen_stub` |

## 2. Release Gate Matrix

| Gate | Acceptance Requirement | Status | Machine-Generated Evidence |
|---|---|:---:|---|
| **Gate A** | Engineering, tests, packaging & CI | `PASS` | Automated pytest suite, packaging, and frontend build checks executed (see CI/test report for exact counts). |
| **Gate B** | Genuine industrial dataset validation | `BLOCKED` | Genuine external industrial datasets (MVTec AD, VisA, BTAD, MPDD) are not mounted in data/real/. Synthetic fixtures isolated. |
| **Gate C** | Detection & localization criteria on real data | `BLOCKED_SYNTHETIC_ONLY` | External real datasets unavailable (Gate B BLOCKED). Synthetic-only macro results: Image AUROC=0.9714, Pixel AUROC=0.9840, AUPRO=0.8859, IoU=0.5884, Dice=0.7351, FAR=1.39%. Targets missed even on synthetic: Image AUROC 0.9714 < 0.98; Pixel AUROC 0.9840 < 0.99; AUPRO 0.8859 < 0.92; IoU 0.5884 < 0.68; Dice 0.7351 < 0.80. |
| **Gate D** | Selective risk policy on independent observations | `BLOCKED` | Exact Clopper-Pearson upper-bound certification requires independent real-data audit with N_def_accepted >= 299 zero failures. Synthetic run any_policy_infeasible=True. |
| **Gate E** | Inference latency (<100 ms P95 on target HW) | `FAIL` | Warm P95 latency 914.08 ms >= 100.0 ms target on cpu. |
| **Gate F** | Physical industrial pilot completed | `BLOCKED` | Requires physical manufacturing site deployment, camera/PLC integration, and shadow-mode validation. |
| **Gate G** | Functional safety boundary documented | `RESTRICTED_ADVISORY_ONLY` | Non-safety-related advisory quality inspection software. No SIL (IEC 61508) or PL (ISO 13849-1) certification claimed. Hardware E-stops must remain independent. |

_Source of truth: `reports/v7_qualification/v7_2_qualification_report.json` | Version `7.2.0` | Commit `d8599f9556` | Provenance `procedural_synthetic_benchmark_fixture` | Timestamp `2026-12-29T11:12:36Z`_

## 3. Track 1 — Macro Benchmark Summary

| Model | Image AUROC | Pixel AUROC | AUPRO | IoU | Dice | False Alarm Rate |
|---|---:|---:|---:|---:|---:|---:|
| **PatchCore** | 0.9774 ± 0.0553 | 0.9914 ± 0.0146 | 0.9237 ± 0.1207 | 0.6683 | 0.7942 | 1.39% |
| **PaDiM** | 0.9800 ± 0.0489 | 0.9892 ± 0.0208 | 0.8987 ± 0.1764 | 0.6696 | 0.7951 | 12.50% |
| **VISTA-VLM V7.2** | 0.9714 ± 0.0702 | 0.9840 ± 0.0227 | 0.8859 ± 0.1750 | 0.5884 | 0.7351 | 1.39% |

### Per-Category VISTA-VLM V7.2 Results (Synthetic Regression Fixtures — NOT Real Industrial Data)

| Category | Provenance | Best Ep | Img AUROC | Pix AUROC | AUPRO | IoU | Dice | Policy Status | Coverage | FP / Def Acc |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `bottle` | `procedural_synthetic_benchmark_fixture` | 2 | 1.0000 | 0.9817 | 0.8896 | 0.5352 | 0.6972 | `VALID_EMPIRICAL_UNBOUNDED` | 100.00% | 0 / 16 |
| `cable` | `procedural_synthetic_benchmark_fixture` | 5 | 0.8281 | 0.9401 | 0.5439 | 0.5044 | 0.6706 | `NO_VALID_OPERATING_POINT` | 0.00% | 0 / 0 |
| `capsule` | `procedural_synthetic_benchmark_fixture` | 5 | 1.0000 | 0.9867 | 0.8950 | 0.5372 | 0.6989 | `VALID_EMPIRICAL_UNBOUNDED` | 100.00% | 0 / 16 |
| `leather` | `procedural_synthetic_benchmark_fixture` | 3 | 1.0000 | 0.9986 | 0.9950 | 0.5795 | 0.7338 | `VALID_EMPIRICAL_UNBOUNDED` | 100.00% | 0 / 16 |
| `tile` | `procedural_synthetic_benchmark_fixture` | 3 | 1.0000 | 0.9975 | 0.9941 | 0.5378 | 0.6994 | `VALID_EMPIRICAL_UNBOUNDED` | 100.00% | 0 / 16 |
| `candle` | `procedural_synthetic_benchmark_fixture` | 5 | 1.0000 | 0.9994 | 0.9978 | 0.8366 | 0.9110 | `INSUFFICIENT_DATA` | 0.00% | 0 / 0 |

## 4. Historical Comparison Summary

- Integrity Check Passed: `True`
- Details: see [V7_2_HISTORICAL_COMPARISON.md](V7_2_HISTORICAL_COMPARISON.md).
