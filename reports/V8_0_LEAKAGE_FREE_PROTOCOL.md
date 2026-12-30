# VISTA-VLM V8.0 Leakage-Free Evaluation Protocol

**Generated:** `2026-12-30T08:29:48Z` | **Split Manifest:** `data/manifests/real/visa_v8_0_split_manifest.json`

## Partition Structure (5-Partition Official VisA Split)
1. **`train`** — Normal reference images (memory-bank coreset & Track B training with synthetic augmentation).
2. **`val_select`** — Architecture, feature layer, smoothing sigma, k-NN aggregation, tiling, prompt ensemble, and Track B early-stopping selection.
3. **`val_calibration`** — Held-out normal-only images for Split Conformal calibration (`alpha=0.05`).
4. **`val_tuning`** — Held-out normal + defective images for pixel threshold (`F1`/`IoU`) and selective-risk band tuning.
5. **`test`** — Final evaluation partition accessed **once** after all selections are frozen (`SplitGuard` enforces `POST_TEST_SELECTION_BLOCKED`).

(A 6th `val_risk_audit` partition is supported across `VisADataset`, `MVTecDataset`, `BTADDataset`, and `MPDDDataset` for independent risk auditing when sufficient defective sample counts exist.)

## Automated Leakage Audit Results
- **Leakage check passed:** `True`
- **Unique canonical paths:** `10821`
- **Unique sample IDs:** `10821`
- **Partition counts:** `{"train": 6927, "val_select": 432, "val_calibration": 1732, "val_tuning": 432, "test": 1298}`

## Historical V7.4 Exposure Disclosure
- **`candle`, `capsules`, `pcb1`**: Previously used for V7.4 ablation selection — **NOT** untouched blind holdouts.
- **Remaining 9 VisA categories**: Previously reported in V7.4 full-12 evaluation — classified as re-evaluated historical public benchmark.
- True blind confirmation requires an unexposed external dataset (e.g., MVTec AD, BTAD, MPDD) once mounted locally.
