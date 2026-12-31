# VISTA-VLM V8.2 Multi-Category Results (Identical Canonical 480-Sample Set)

| Model / Variant | Img AUROC | Pix AUROC | AUPRO | IoU | Dice | FAR | Tiny Recall | Tiny IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `VISTA_Memory_V8_1_Baseline` | 0.9623 | 0.9938 | 0.9525 | 0.2530 | 0.3923 | 12.08% | 42.17% | 0.0546 |
| `PatchCore_1NN_Baseline` | 0.9579 | 0.9919 | 0.9436 | 0.2515 | 0.3888 | 10.83% | 41.38% | 0.0570 |
| `VISTA_Memory_V8_2_Guided` | 0.9642 | 0.9946 | 0.9547 | 0.2576 | 0.3977 | 10.83% | 39.52% | 0.0569 |
| `VISTA_Memory_V8_2_AdaptiveROI2_Guided` | 0.9479 | 0.9947 | 0.9544 | 0.2716 | 0.4127 | 9.17% | 40.27% | 0.0931 |
| `VISTA_Memory_V8_2_Stride7_Guided` | 0.9675 | 0.9943 | 0.9584 | 0.2801 | 0.4259 | 6.67% | 40.70% | 0.0747 |
| `VISTA_Memory_V8_2_AdaptiveROI2_Hyst` | 0.9479 | 0.9939 | 0.9544 | 0.2715 | 0.4126 | 9.17% | 39.48% | 0.0927 |
| `PaDiM_DiagMahal_Baseline` | 0.7415 | 0.9625 | 0.8191 | 0.0755 | 0.1298 | 9.17% | 15.21% | 0.0199 |
| `VISTA-Full:v8_2_percat_fpn_catcond_s42` | 0.9473 | 0.9938 | 0.9500 | 0.2457 | 0.3732 | 13.75% | 42.39% | 0.0565 |
| `VISTA-Edge:stfpm_mobilenet_v3_small_256` | 0.6467 | 0.9387 | 0.7437 | 0.0401 | 0.0754 | 20.42% | 21.43% | 0.0207 |
| `VISTA-Edge:stfpm_resnet18_256` | 0.6517 | 0.9512 | 0.7734 | 0.0440 | 0.0787 | 9.58% | 20.72% | 0.0061 |

![Per-Category Heatmap](../experiments/v8_2/figures/v8_2_per_category_heatmap.png)
