# VISTA-VLM V8.1 Leakage-Free Split Protocol

## Official Source vs Custom 5-Partition Protocol
VisA provides official `split_csv/1cls.csv` (`train` normal-only pool and `test` normal + anomaly pool).
To eliminate V7.4's test-set ablation leakage while keeping disjoint selection/calibration/tuning sets, V8.0 and V8.1 subdivide those official pools deterministically (`seed=42`) into 5 disjoint partitions:
1. `train` — Normal reference images (memory bank / Track B training).
2. `val_select` — Architecture, ROI blend, LoRA/checkpoint & prompt selection.
3. `val_calibration` — Normal-only split-conformal calibration & ROI trigger threshold.
4. `val_tuning` — Pixel/image threshold & selective-policy tuning.
5. `test` — Disjoint evaluation partition (1,298 images across 12 categories).

## Historical Exposure Disclosure
Because all 12 VisA categories were previously examined in V7.4 and V8.0, VisA V8.1 results are **NOT** described as an unseen external blind benchmark. Truly blind external validation requires mounting MVTec AD, BTAD, or MPDD after freezing all V8.1 model decisions.

## Automated Guards
`SplitGuard` & `validate_no_partition_leakage()` enforce zero overlap by canonical path, sample ID, and SHA-256 content hash, and block `test`/`val_risk_audit` access for any selection/tuning purpose.
