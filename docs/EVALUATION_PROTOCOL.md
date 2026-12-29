# VISTA-VLM V7.2 Evaluation Protocol & Metric Standards

**Document ID:** `V7_2-DOC-EVL-001`  
**Version:** 7.2.0  
**Status:** ACTIVE  
**Date:** 2026-12-29  

---

## 1. Strict Benchmark Group Separation

Results from different protocols or provenances are **never mixed into a single metric**:

1. **Synthetic Regression Testing** — Procedural synthetic fixtures (`data/synthetic_fixtures/`, `is_real=false`). For CI, architecture checks, and regression validation only.
2. **Official-Protocol Real-Data Evaluation** — Untouched official train/test partitions (`protocol="official"`, `is_real=true`).
3. **Custom Multi-Partition Research Evaluation** — Deterministic 4/5/6-partition zero-leakage splits on real datasets.
4. **Cross-Dataset Generalization** — Train/fit on MVTec AD, evaluate zero-shot on VisA / BTAD.
5. **Industrial Pilot Evaluation** — Physical partner site camera + PLC shadow-mode validation.

---

## 2. Partition Responsibilities

| Partition | Responsibility | Permitted Uses |
|---|---|---|
| `train` | Nominal memory bank fitting & model optimization | Backprop, coreset fitting |
| `val_selection` | Early stopping & best-checkpoint selection | Checkpoint selection, LR plateau |
| `val_calibration` | Normal-only split-conformal calibration | Quantile threshold `tau_c`, OOD fitting |
| `val_tuning` | Operating-point & threshold selection | Pixel threshold, uncertainty band `delta` |
| `val_risk_audit` | Independent selective-policy risk audit | Verifying chosen `delta` without selection bias |
| `test` | Final untouched performance evaluation | **Read-only final metrics** |

The final `test` partition must **never** be used for backpropagation, early stopping, LR scheduling, checkpoint selection, hyperparameter selection, weight tuning, or threshold/band selection.

---

## 3. Exact Selective-Risk Denominators

| Quantity | Exact Formula |
|---|---|
| `false_pass_rate` | `false_passes / defective_accepted` |
| `defect_escape_rate_of_all_defects` | `false_passes / total_defective` |
| `false_alarm_rate` | `false_alarms / normal_accepted` |
| `selective_risk` | `(false_passes + false_alarms) / accepted_samples` |
| `coverage` | `accepted_samples / total_samples` |
| `abstention_rate` / `human_escalation_rate` | `(total_samples - accepted_samples) / total_samples` |

- Two-sided confidence intervals use the **Wilson Score interval** (`scipy.stats.norm.ppf`).
- One-sided defect-escape upper bounds use the exact **Clopper-Pearson Beta quantile** (`scipy.stats.beta.ppf`).
- Zero observed failures do **not** prove zero failure probability: certifying `false_pass_rate <= 1%` at `95%` confidence requires `N_def_accepted >= 299` independent zero-failure defective observations.

---

## 4. Release Gate Targets (Fixed Before Final Test Evaluation)

| Metric | Target |
|---|---:|
| Image AUROC | >= 0.98 |
| Pixel AUROC | >= 0.99 |
| AUPRO | >= 0.92 |
| IoU | >= 0.68 |
| Dice | >= 0.80 |
| False Alarm Rate | <= 5% |
| Autonomous Coverage | >= 80% (only if risk constraints pass) |
| False-Pass Risk | Within statistically justified upper bound |
| P95 Inference Latency | < 100 ms on specified target hardware |

Synthetic-only runs cannot satisfy Gate B, Gate C, or Gate D. Gate statuses are generated automatically from `reports/v7_qualification/v7_2_qualification_report.json` via `vista_vlm/evaluation/report_generator.py`.
