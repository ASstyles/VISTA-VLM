# VISTA-VLM V8.1 Tiny-Defect (`<0.1%` Area) Localization Study

## Comparison: V8.0 vs V8.1 (All 12 VisA Categories, 5-Partition Protocol)

| Variant | Image AUROC | Pixel AUROC | AUPRO | IoU | Dice | FAR | Tiny Recall (`<0.1%`) | Tiny Region IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| VISTA-Memory Global (518px) | 0.9545 | 0.9846 | 0.9379 | 0.3221 | 0.4705 | 5.54% | 48.78% | 0.0228 |
| VISTA-Memory + Adaptive ROI | 0.9623 | 0.9862 | 0.9536 | 0.3568 | 0.5142 | 4.47% | 52.81% | 0.0266 |
| VISTA-Memory + Adaptive ROI + CC | 0.9623 | 0.9866 | 0.9536 | 0.3569 | 0.5143 | 4.47% | 52.26% | 0.0259 |

### V8.0 Baseline Reference
- Image AUROC: `0.9538` | Pixel AUROC: `0.9842` | AUPRO: `0.9372` | IoU: `0.3226` | Dice: `0.4734` | Tiny Detection Recall: `46.90%` | Tiny Mean IoU: `0.0233` | Missed tiny regions: `1,780`.

### Adaptive ROI Configuration (Selected Strictly on `val_select`)
```json
{
  "trigger_q": 0.85,
  "roi_size_frac": 0.45,
  "blend_weight": 0.75,
  "min_comp_area": 0
}
```

![Defect Size Comparison](../experiments/v8_1/figures/v8_1_defect_size_comparison.png)
