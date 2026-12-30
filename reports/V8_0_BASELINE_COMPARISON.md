# VISTA-VLM V8.0 Fair Baseline Comparison

**Generated:** `2026-12-30T08:29:48Z`

All models evaluated on **identical** 5-partition splits, identical verified pretrained DINOv2 ViT-S/14 backbone, identical resolution (`518×518`), and independent `val_tuning` thresholds. `EfficientAD` is excluded from pretrained comparisons because its local implementation uses an uninitialized `SmallCNN` teacher.

| Paired Comparison | Δ Img AUROC | 95% Paired Boot CI | Δ Pix AUROC | Δ IoU | W/T/L (Img) | Wilcoxon p |
|---|---:|---:|---:|---:|---:|---:|
| `VISTA-Memory V8.0 (Track A)__vs__PatchCore` | 0.0115 | [0.0017, 0.0241] | 0.0236 | 0.0231 | 10/0/2 | 0.026855 |
| `VISTA-Memory V8.0 (Track A)__vs__PaDiM` | 0.2050 | [0.1447, 0.2632] | 0.0472 | 0.2187 | 12/0/0 | 0.000488 |

## 5-Seed Coreset Sampling Stability (Track A)
**Scope:** `coreset_sampling_stability_only` — Measures sensitivity to coreset k-center random initialization/subsampling across 5 seeds. NOT 5 independent full neural network training runs.

```json
{
  "image_auroc": {
    "mean": 0.9557,
    "std": 0.0018
  },
  "pixel_auroc": {
    "mean": 0.9842,
    "std": 0.0008
  },
  "aupro": {
    "mean": 0.9378,
    "std": 0.0031
  },
  "iou": {
    "mean": 0.3229,
    "std": 0.0018
  },
  "dice": {
    "mean": 0.4732,
    "std": 0.0021
  },
  "far": {
    "mean": 0.0554,
    "std": 0.0031
  }
}
```
