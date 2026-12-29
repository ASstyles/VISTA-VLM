# VISTA-VLM V7.2 — Authentic Historical Comparison Report

**Date:** 2026-12-29  
**Module:** [`vista_vlm/evaluation/historical_comparison.py`](../vista_vlm/evaluation/historical_comparison.py)  
**Validation Check (`validate_historical_comparison()`):** **`PASSED` (`[]` errors)**

---

## 1. Defect Remediated

In V7.1, `scripts/run_v7_qualification.py` lines 318–319 assigned the exact same Python object to both model labels:
```python
cat_eval["VISTA-VLM V7.1"] = vista_res
cat_eval["VISTA-VLM V7.0"] = vista_res
```
and lines 349–350 duplicated `bootstrap_cis["VISTA-VLM V7.0"] = boot_ci`.

V7.2 removes the alias completely, reconstructs authentic V7.0 metadata directly from Git commit `aa36918`, records separate commit hashes, configurations, model identities, and checkpoint SHA-256 digests, and enforces automated rejection of duplicated/aliased result payloads.

---

## 2. Authentic Version Lineage & Provenance

| Model Version | Source Commit | Execution Mode | Lifecycle & Scoring | Epochs | Provenance |
|---|---|---|---|---:|---|
| **VISTA-VLM V7.0** | `aa369181b1b9` | Archived Git artifact | `train_before_memory_bank`, linear clamped memory, `w_head=0.20` | 1 | `procedural_synthetic_benchmark_fixture` |
| **VISTA-VLM V7.1** | `d8599f955635` | Archived Git artifact | `memory_first_unified_scoring`, exp-calibrated memory, `w=(0.40,0.30,0.30)` | 1 | `procedural_synthetic_benchmark_fixture` |
| **VISTA-VLM V7.2** | HEAD (live run) | Live multi-epoch run | `VISTATrainer`, cosine LR, disjoint `val_selection`, SDPA attention | 5 | `procedural_synthetic_benchmark_fixture` |

*Protocol Difference Note:* V7.0 and V7.1 used `strict_4_partition_zero_leakage` (`train=20` normal). V7.2 used `deterministic_5partition_disjoint_val_selection` (`train=16`, `val_selection=4` normal, keeping `val_calibration=20`, `val_tuning`, and `test` strictly disjoint and identical). All three evaluations are on **synthetic regression fixtures (`is_real=false`)**, NOT real industrial datasets.

---

## 3. Macro Metric Comparison (6 Categories: bottle, cable, capsule, leather, tile, candle)

| Metric | V7.0 (`aa36918`) | V7.1 (`d8599f9`) | V7.2 (Live) | Δ (V7.1 − V7.0) | Δ (V7.2 − V7.1) | Δ (V7.2 − V7.0) |
|---|---:|---:|---:|---:|---:|---:|
| **Image AUROC** | 0.9305 ± 0.0935 | 0.9618 ± 0.0936 | **0.9714 ± 0.0702** | +0.0313 | **+0.0096** | **+0.0409** |
| **Pixel AUROC** | 0.9860 ± 0.0239 | 0.9874 ± 0.0212 | 0.9840 ± 0.0227 | +0.0014 | −0.0034 | −0.0020 |
| **AUPRO** | 0.8977 ± 0.1703 | 0.8938 ± 0.1758 | 0.8859 ± 0.1750 | −0.0039 | −0.0079 | −0.0118 |
| **IoU** | 0.5649 | 0.5783 | **0.5884** | +0.0134 | **+0.0101** | **+0.0235** |
| **Dice** | 0.7174 | 0.7258 | **0.7351** | +0.0084 | **+0.0093** | **+0.0177** |
| **False Alarm Rate** | 0.00% | 0.00% | 1.39% | +0.00% | +1.39% | +1.39% |

**Interpretation (Honest Trade-Offs):**  
- Moving from 1-epoch V7.1 to 5-epoch V7.2 (`VISTATrainer`, cosine LR, disjoint `val_selection`) raised Macro Image AUROC (**+0.0096**, cutting std from `0.0936` to `0.0702`, driven by Cable improving from `0.7708` to `0.8281`), IoU (**+0.0101**), and Dice (**+0.0093**).
- Slight regressions occurred in Pixel AUROC (−0.0034), AUPRO (−0.0079), and FAR (+1.39%, driven by `capsule` at `8.33%` vs `0.00%` on the other 5 categories) — reported transparently without suppression.
- All three checkpoints/artifacts originate from genuinely distinct executions. Note that V7.2 trained on 16 instead of 20 normal images due to carving out 4 images for disjoint `val_selection`.

---

## 4. Regression Tests Added

`tests/test_v7_2_historical_and_gates.py` explicitly verifies:
1. Same-object aliasing (`entry, entry`) is rejected (`INVALID_ALIAS`, `DUPLICATE_IDENTITY`, `DUPLICATE_CHECKPOINT`, `IDENTICAL_RESULTS`).
2. Distinct copies with byte-for-byte identical metrics are rejected (`IDENTICAL_RESULTS`).
3. Archived V7.0 (`aa36918`) and V7.1 (`d8599f9`) entries pass validation as genuinely distinct historical executions.
