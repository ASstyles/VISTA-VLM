# VISTA-VLM V8.1 Research Roadmap

## Primary Objective
Raise real industrial anomaly detection performance — **especially tiny-defect (`<0.1%` image area) recall and spatial localization** — while establishing reusable zero-cost cloud training infrastructure (Kaggle T4/T4x2 & Google Colab G4 Blackwell).

## Completed V8.1 Milestones
- **V8.1-A:** Track A (`VISTA-Memory`) verified pretrained DINOv2 + portable pipeline across all 12 VisA categories.
- **V8.1-B:** Unified 12-category `VISTA-Full` training with fixed neural-direct loss & Focal-Tversky loss.
- **V8.1-C:** Category-conditioned `CategoryConditioningFiLM` modulation for single-model 12-category generalization.
- **V8.1-D:** LoRA (`rank=8`, Q/V last 4 blocks) and partial DINOv2 fine-tuning (last 2 blocks).
- **V8.1-E:** Tiny-defect synthetic augmentation (`generate_tiny_defect_mask`: pinholes, micro-scratches, tiny chips).
- **V8.1-F:** Adaptive coarse-to-fine ROI refinement (`AdaptiveROIRefiner`, trigger calibrated on `val_calibration`, blend on `val_select`).
- **V8.1-G:** Knowledge distillation into compact `VISTATinyStudent` CNN.
- **V8.1-H:** Track C CLIP ViT-B/16 multi-template prompt ensemble + multi-crop ROI verification.
- **V8.1-K:** RTX 2050 CUDA & CPU sustained inference profiling.

## Remaining Cloud / Data Milestones
- Execute full 15-epoch multi-seed runs on Kaggle T4x2 or Colab G4 via `notebooks/cloud/` when cloud sessions are available.
- Mount independent external datasets (MVTec AD, BTAD, MPDD) under their official licenses for truly blind holdout evaluation.
- Collect >= 299 independent zero-failure defective samples per category to achieve statistically valid sub-1% Clopper-Pearson upper bounds.
