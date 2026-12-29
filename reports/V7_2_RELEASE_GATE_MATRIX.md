# VISTA-VLM V7.2 — Release Gate Matrix

Auto-generated directly from machine-readable qualification JSON. No manual status overrides permitted.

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
