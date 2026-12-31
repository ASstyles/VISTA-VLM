# VISTA-VLM V8.2 Tiny-Defect (`<0.1%` Area) Localization Research

V8.1 achieved `0.9866` Pixel AUROC yet only `0.0259` Tiny-Region IoU because a 5×5px defect upsampled through 14px DINOv2 stride + `sigma=2.5` blur expands to ~30×30px (`25/900 ≈ 0.028` IoU).

V8.2 evaluates: (1) sharper smoothing (`sigma=1.0–1.5`), (2) fast **RGB Guided Filtering**, (3) **Block-4-weighted multi-layer distance**, (4) **half-patch shifted 2×2 stride-7 grid**, (5) **peak-relative hysteresis thresholding**, and (6) **Adaptive ROI 2.0**.

![Tiny Defect Ablation](../experiments/v8_2/figures/v8_2_tiny_defect_ablation.png)
