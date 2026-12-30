# VISTA-VLM V8.1 Calibration Analysis

- **Primary Calibration:** Split-conformal finite-sample calibration fit exclusively on normal-only `val_calibration` (`target_false_alarm_rate = 0.05`).
- **Threshold Tuning:** Pixel segmentation thresholds tuned strictly on `val_tuning` (never `test`).
- **CLIP Disclosure:** Track C cosine similarities are raw uncalibrated similarity margins in `[-2, 2]`, never treated as probabilities.
