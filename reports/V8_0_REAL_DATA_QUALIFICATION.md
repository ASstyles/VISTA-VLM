# VISTA-VLM V8.0 Real-Data Qualification (Full 12-Category VisA)

**Generated:** `2026-12-30T08:29:48Z` | **Experiment ID:** `v8_0_real_visa_full12_20261230T082303Z_s42_627a5855`
**Protocol:** `official_visa_split_csv_v8_5partition` | **Selected Config (`val_select` ONLY):** `b4812_cs4000_s2.5_3nn_mean_max_f1`
**Test Sample Count:** `1298` | **Source Artifact:** `reports/v8_0_qualification/v8_0_real_visa_full12_s42.json`

## Macro-Average Results (All 12 Real VisA Categories)

| Model | Image AUROC | Pixel AUROC | AUPRO | IoU | Dice | FAR |
|---|---:|---:|---:|---:|---:|---:|
| **PatchCore** | 0.9422 ± 0.0395 | 0.9606 | 0.8856 | 0.2996 | 0.4499 | 5.77% |
| **PaDiM** | 0.7487 ± 0.1020 | 0.9369 | 0.7157 | 0.1039 | 0.1764 | 50.08% |
| **VISTA-Memory V8.0 (Track A)** | 0.9538 ± 0.0373 | 0.9842 | 0.9372 | 0.3226 | 0.4734 | 5.68% |

## Per-Category Test Results

| Category | N Test | V8 ImgAUC | V8 PixAUC | V8 AUPRO | V8 IoU | V8 Dice | V8 FAR | PatchCore ImgAUC | PaDiM ImgAUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `visa/candle` | 120 | 0.9458 | 0.9952 | 0.9748 | 0.2452 | 0.3939 | 3.33% | 0.9175 | 0.8306 |
| `visa/capsules` | 96 | 0.9847 | 0.9889 | 0.9798 | 0.3397 | 0.5071 | 0.00% | 0.9764 | 0.6486 |
| `visa/cashew` | 90 | 0.9700 | 0.9455 | 0.8738 | 0.3689 | 0.5390 | 0.00% | 0.9333 | 0.6472 |
| `visa/chewinggum` | 90 | 0.9894 | 0.9939 | 0.9337 | 0.4820 | 0.6505 | 3.33% | 0.9839 | 0.9372 |
| `visa/fryum` | 90 | 0.9789 | 0.9554 | 0.9255 | 0.2876 | 0.4467 | 13.33% | 0.9867 | 0.7889 |
| `visa/macaroni1` | 120 | 0.9028 | 0.9962 | 0.9189 | 0.1709 | 0.2919 | 1.67% | 0.8967 | 0.7431 |
| `visa/macaroni2` | 120 | 0.8661 | 0.9960 | 0.9497 | 0.1716 | 0.2930 | 13.33% | 0.8514 | 0.6581 |
| `visa/pcb1` | 120 | 0.9469 | 0.9939 | 0.9622 | 0.6476 | 0.7861 | 5.00% | 0.9533 | 0.7544 |
| `visa/pcb2` | 120 | 0.9367 | 0.9837 | 0.9258 | 0.1967 | 0.3287 | 3.33% | 0.9317 | 0.6014 |
| `visa/pcb3` | 121 | 0.9784 | 0.9886 | 0.9088 | 0.2664 | 0.4207 | 1.64% | 0.9702 | 0.6945 |
| `visa/pcb4` | 121 | 0.9631 | 0.9812 | 0.9187 | 0.2776 | 0.4345 | 9.84% | 0.9577 | 0.8557 |
| `visa/pipe_fryum` | 90 | 0.9822 | 0.9913 | 0.9750 | 0.4171 | 0.5887 | 13.33% | 0.9478 | 0.8250 |

## Macro vs Sample-Weighted vs Pooled Diagnostic (VISTA-Memory V8.0 (Track A))
- **Unweighted Macro Image AUROC:** `0.9538`
- **Sample-Weighted Image AUROC:** `0.9508` (`N=1298`)
- **Hierarchical Stratified Bootstrap 95% CI (1,000 resamples):** `{'point': 0.9538, 'mean': 0.9531, 'std': 0.011, 'ci_lower': 0.9296, 'ci_upper': 0.9716}`
- **Pooled Diagnostic Image AUROC (diagnostic ONLY):** `0.9399`

## Exposure Notice
All 12 VisA categories were previously reported in V7.4 (`candle`, `capsules`, `pcb1` used in V7.4 ablation selection). These results are re-evaluated historical public benchmark evidence under the leakage-free 5-partition V8.0 protocol, not blind external holdout confirmation.
