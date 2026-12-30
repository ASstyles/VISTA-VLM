# VISTA-VLM V8.1 Fair Baseline Comparison

| Model | Track | Image AUROC | Pixel AUROC | AUPRO | IoU | Dice | FAR |
|---|---|---:|---:|---:|---:|---:|---:|
| VISTA-Memory Global (518px) | 0.9545 | 0.9846 | 0.9379 | 0.3221 | 0.4705 | 5.54% | 48.78% | 0.0228 |
| VISTA-Memory + Adaptive ROI | 0.9623 | 0.9862 | 0.9536 | 0.3568 | 0.5142 | 4.47% | 52.81% | 0.0266 |
| VISTA-Memory + Adaptive ROI + CC | 0.9623 | 0.9866 | 0.9536 | 0.3569 | 0.5143 | 4.47% | 52.26% | 0.0259 |
| PatchCore (V8.0 same splits) | Baseline | 0.9422 | 0.9606 | 0.8856 | 0.2996 | 0.4499 | 5.77% |
| PaDiM (V8.0 same splits) | Baseline | 0.7487 | 0.9369 | 0.7157 | 0.1039 | 0.1764 | 50.08% |
| VISTATinyStudent (distilled, scratch 176k) | Student | 0.5156 | 0.7256 | 0.5256 | 0.0100 | 0.0198 | N/A |

> **Honest Negative Result (`VISTATinyStudent`):** While `VISTATinyStudent` (`176,162` params) is **12× faster on CPU** (`46.04 ms` vs `586.93 ms` P50), training from random initialization on 180 normal images + synthetic defects failed to match DINOv2 accuracy (`macro_AUC=0.5156`, `pix_AUC=0.7256`, `IoU=0.0100`). A pretrained compact backbone (e.g., MobileNetV3/ResNet18) and larger cloud-scale distillation dataset are needed.

All VisA comparisons share identical 5-partition splits (`seed=42`), verified pretrained DINOv2 ViT-S/14 features, and `val_calibration`/`val_tuning`-only threshold selection.
