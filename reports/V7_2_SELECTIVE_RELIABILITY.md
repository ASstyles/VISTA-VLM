# VISTA-VLM V7.2 — Selective Prediction Reliability Report

**Date:** 2026-12-29  
**Module:** [`vista_vlm/calibration/selective.py`](../vista_vlm/calibration/selective.py)  
**Authoritative Source:** [`reports/v7_qualification/v7_2_qualification_report.json`](v7_qualification/v7_2_qualification_report.json)  
**Target Risk:** `<= 1.0%` false-pass risk | **Min Coverage:** `>= 50.0%` | **Confidence:** `95%`

---

## 1. Root Cause Remediated

In V7.1, `SelectivePredictor.calibrate_uncertainty_band()`:
1. Accepted `target_risk = 0.01` and **never used it** to filter candidate policies (only logged it).
2. Silently relaxed `min_coverage` when no candidate satisfied it.
3. Selected the least-bad unsafe candidate instead of returning `NO_VALID_OPERATING_POINT`.
4. Mixed risk denominators across defective and total sample counts.

V7.2 rebuilds `SelectivePredictor` with `optimize_operating_point()`, `audit_policy()`, `save_policy()` / `load_policy()` (SHA-256 verified), exact Wilson intervals (`scipy.stats.norm.ppf`), exact one-sided Clopper-Pearson upper bounds (`scipy.stats.beta.ppf`), strict input validation, and fail-closed `HUMAN_REVIEW_REQUIRED` routing whenever no feasible policy exists.

---

## 2. Formal Denominator Definitions

| Metric | Formula |
|---|---|
| `false_pass_rate` | `false_passes / defective_accepted` |
| `defect_escape_rate_of_all_defects` | `false_passes / total_defective` |
| `false_alarm_rate` | `false_alarms / normal_accepted` |
| `selective_risk` | `(false_passes + false_alarms) / accepted_samples` |
| `coverage` | `accepted_samples / total_samples` |
| `abstention_rate` / `human_escalation_rate` | `(total_samples - accepted_samples) / total_samples` |

**Zero-Failure Sample Size Requirement:**  
Using the exact one-sided Clopper-Pearson bound $UB = 1 - (1 - 0.95)^{1/n}$, certifying true false-pass risk $\le 1\%$ at $95\%$ confidence with 0 observed failures requires **`N_def_accepted >= 299`** independent real defective observations (at $n = 298$, $UB = 1.0004\% > 1\%$).

---

## 3. V7.2 Per-Category Policy Results (Synthetic Fixtures — NOT Production Certified)

| Category | Empirical Policy Status (`target_risk<=1%, cov>=50%`) | Strict 95% Clopper-Pearson Bound Status | Selected `delta` | Test Coverage | False Passes / Def Accepted | Observed FP Rate | Exact 95% UB |
|---|---|---|---:|---:|---:|---:|---:|
| `bottle` | `VALID_EMPIRICAL_UNBOUNDED` | **`NO_VALID_OPERATING_POINT`** | `0.0000` | 100.00% | 0 / 16 | 0.00% | 17.07% |
| `cable` | **`NO_VALID_OPERATING_POINT`** | **`NO_VALID_OPERATING_POINT`** | `None` | **0.00%** | 0 / 0 | `None` | 100.00% |
| `capsule` | `VALID_EMPIRICAL_UNBOUNDED` | **`NO_VALID_OPERATING_POINT`** | `0.0000` | 100.00% | 0 / 16 | 0.00% | 17.07% |
| `leather` | `VALID_EMPIRICAL_UNBOUNDED` | **`NO_VALID_OPERATING_POINT`** | `0.0000` | 100.00% | 0 / 16 | 0.00% | 17.07% |
| `tile` | `VALID_EMPIRICAL_UNBOUNDED` | **`NO_VALID_OPERATING_POINT`** | `0.0000` | 100.00% | 0 / 16 | 0.00% | 17.07% |
| `candle` | **`INSUFFICIENT_DATA`** | **`INSUFFICIENT_DATA`** | `None` | **0.00%** | 0 / 0 | `None` | 100.00% |

---

## 4. Cable False-Pass Case Study (V7.1 vs V7.2)

| Metric | V7.1 (Broken Risk Engine) | V7.2 (Risk-Constrained Fail-Closed) |
|---|---:|---:|
| Cable Test Image AUROC | 0.7708 (1 epoch) | **0.8281** (5 epochs, +0.0573) |
| Policy Status | Silently accepted unsafe policy (`delta=0.0383`) | **`NO_VALID_OPERATING_POINT`** |
| Autonomous Coverage | 46.43% (13 / 28, violated `min_coverage=50%`) | **0.00%** (all routed to `HUMAN_REVIEW`) |
| Accepted Defective Samples | 9 | 0 |
| False Passes | **3 / 9 (33.33%)** | **0 / 0** (unqualified; escalated to human) |
| Exact 95% Upper Bound | 65.51% | 100.00% (honestly flagged unqualified) |

**VisA `candle` Finding:** `val_tuning` contained `N=4, normal=0, defective=4` (single-class tuning set under folder-based splitting). V7.2 honestly returned `INSUFFICIENT_DATA` and disabled autonomous acceptance rather than inventing an uncertainty band.

---

## 5. Gate D Status & Verification

- **Gate D Status:** `BLOCKED` (synthetic fixtures only; zero categories meet the 299-defect independent real-data audit bound).
- **Regression Tests:** `tests/test_v7_2_selective.py` (10 tests covering zero/multiple false passes, zero accepted, zero accepted defective, all accepted, all abstained, `NO_VALID_OPERATING_POINT`, single-class tuning, non-finite scores, negative thresholds, independent audit, and SHA-256 tamper rejection) — **all passing**.
