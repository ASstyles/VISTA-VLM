# VISTA-VLM V7.4 — Selective Reliability & Calibration Report

## 1. Statistical Certification Requirement

Exact one-sided Clopper-Pearson upper confidence bound for `< 1.0%` false-pass rate at `95%` confidence requires:

$$n_{\text{def, accepted}} \ge \left\lceil \frac{\ln(1 - 0.95)}{\ln(1 - 0.01)} \right\rceil = 299 \text{ zero-failure observations.}$$

On official VisA `split_csv/1cls.csv`, each category has only **~20 defective tuning images** and **~80 defective untouched test images** — making per-category statistical certification mathematically impossible from VisA alone.

## 2. Per-Category Real VisA Selective-Risk Outcomes

Source: `reports/v7_4_qualification/v7_4_real_visa_full12_s42.json` (`target_risk=0.01`, `confidence=0.95`, `min_coverage=0.50`).

- **Strict upper-bound policy (`enforce_upper_bound=True`):** **`NO_VALID_OPERATING_POINT` on 12/12 categories** (routes safely to `HUMAN_REVIEW`; zero false certifications issued).
- **Empirical policy (`enforce_upper_bound=False`):**
  - `9/12` categories: `NO_VALID_OPERATING_POINT` (`coverage=0.00%`, `HUMAN_REVIEW`).
  - `chewinggum`: `VALID_EMPIRICAL_UNBOUNDED`, `coverage=100%`, `FP=8/80`, `UB95=17.32%`.
  - `fryum`: `VALID_EMPIRICAL_UNBOUNDED`, `coverage=100%`, `FP=21/80`, `UB95=35.56%`.
  - `pcb3`: `VALID_EMPIRICAL_UNBOUNDED`, `coverage=100%`, `FP=22/80`, `UB95=36.89%`.
- **Gate D Status:** **`FAIL`** (no category certified `< 1%` FP upper bound at 95% confidence).
- **Visual:** `experiments/v7_4/figures/risk_coverage_full12.png`.
