# VISTA-VLM V7.4 — Detection Accuracy & Baseline Comparison

All numbers derive from `reports/v7_4_qualification/v7_4_real_visa_full12_s42.json` (`1,730` untouched real VisA test images, `12/12` categories, verified pretrained `facebook/dinov2-small`).

## Key Findings

1. **False Alarm Rate met target (`<= 5%`):** Macro FAR dropped from `18.33%` (V7.3 pilot) to **`4.81%`** across all 12 real VisA categories (5-seed mean `4.94% ± 0.27%`). Conformal calibration (`n_cal = 90–181`) stabilized false alarms dramatically compared to V7.3's `max_cal = 24`.
2. **Strong statistical superiority over PaDiM:** `12/12` category wins, macro Image AUROC `+0.2109` (Wilcoxon `p = 0.000488`, 95% stratified bootstrap CI `[+0.1533, +0.2723]`).
3. **Competitive image detection & superior localization vs PatchCore:** Won `8/12` categories on Image AUROC (`0.9409` vs `0.9426`, Δ = `-0.0018`, `p = 0.6772`) while beating PatchCore on **all four** localization metrics: Pixel AUROC (`+0.0249`), AUPRO (`+0.0324`), IoU (`+0.0379`), and Dice (`+0.0353`).
4. **Hardest categories:** `macaroni2` (`0.8200` — multiple overlapping pasta objects), `macaroni1` (`0.8973`), `pcb2` (`0.9200`), and `pcb1` (`0.9263`). Strongest: `pipe_fryum` (`0.9959`), `pcb4` (`0.9877`), `chewinggum` (`0.9703`), `capsules` (`0.9641`).
5. **Visual artifacts:** See `experiments/v7_4/figures/baseline_comparison_image_auroc.png` and `experiments/v7_4/figures/roc_curves_full12.png`.
