# VISTA-VLM V8.0 Tiny-Defect Localization Study

**Generated:** `2026-12-30T08:29:48Z`

## Track A Defect-Size Stratification (All 12 Real VisA Test Categories)

| Defect Size Bucket | Region Count | Missed Regions | Detection Recall | Loc Recall (>=10%) | Mean Region IoU | Mean Region Dice | Boundary F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| tiny (<0.1%) | 3229 | 1780 | 46.90% | 45.76% | 0.0233 | 0.0378 | 0.0465 |
| small (0.1-1%) | 478 | 107 | 79.49% | 75.04% | 0.2380 | 0.3449 | 0.1768 |
| medium (1-5%) | 87 | 13 | 96.04% | 82.46% | 0.3769 | 0.4986 | 0.1329 |
| large (>5%) | 27 | 0 | 100.00% | 100.00% | 0.6312 | 0.7527 | 0.1349 |

- **Total False-Positive Predicted Regions (all 12 test categories):** `2304`

## Overlapping 2x2 High-Resolution Tiling Study (`val_select` ONLY)
Categories: `['candle', 'capsules', 'cashew', 'pcb1']` | Mean Latency: `{"global_518": 122.59, "tiled_2x2_518": 447.67}`

| Strategy | Img AUROC | Pix AUROC | AUPRO | IoU | Dice | Tiny Recall | Tiny IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| `global_518` | 0.9301 | 0.9899 | 0.9576 | 0.3572 | 0.5230 | 50.67% | 0.0679 |
| `tiled_2x2_518` | 0.9380 | 0.9908 | 0.9636 | 0.3955 | 0.5638 | 62.71% | 0.1124 |
| `hybrid_global_tiled` | 0.9437 | 0.9938 | 0.9726 | 0.3952 | 0.5634 | 63.90% | 0.1142 |

Visual overlays generated in `experiments/v8_0/figures/localization_examples.png` and `experiments/v8_0/figures/defect_size_stratification.png`.
