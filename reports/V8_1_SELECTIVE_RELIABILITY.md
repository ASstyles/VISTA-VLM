# VISTA-VLM V8.1 Selective Reliability & Risk Audit

- **Target:** One-sided 95% Clopper-Pearson upper confidence bound `< 1.0%` false-pass rate.
- **Statistical Requirement:** At zero observed failures (`k=0`), proving UB `< 0.01` requires **n >= 299 independent accepted defective samples per category**.
- **VisA Constraint:** Under the 5-partition protocol, each VisA category test split contains ~60 defective images — mathematically insufficient to certify `< 1%` per-category false-pass UB.
- **Status:** **`FAIL` (insufficient independent defect count per category)**. Uncertain items route to `HUMAN_REVIEW`. Permitted dispositions: `ACCEPT`, `REJECT`, `HOLD`, `QUARANTINE`, `HUMAN_REVIEW`.
