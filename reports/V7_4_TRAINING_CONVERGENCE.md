# VISTA-VLM V7.4 — Training Convergence & Partial Fine-Tuning Report

Source: `experiments/v7_4/decoder_training_comparison.json`  
Dataset: Real VisA `candle` (`60` train normal, `8` held-out normal `val_selection`, `40` `val_calibration`), `batch_size=1`, `grad_accum_steps=4`, `AMP=True`, `NVIDIA GeForce RTX 2050` (4 GB VRAM).  
Figures: `experiments/v7_4/figures/train_candle_frozen_decoder_5ep.png`, `experiments/v7_4/figures/train_candle_finetune_last2_5ep.png`.

> [!NOTE]
> Synthetic anomaly augmentation is used during decoder training; it is **not** real-defect supervision.

## 1. Bugs Found & Fixed During GPU Training

1. **Transformers 5.x offline `.train()` kernel fetch:** Calling `model.train()` propagated into frozen `Dinov2Model`, triggering `kernelize(Mode.TRAINING)` network lookups (`403 Forbidden`). Fixed in `vista_vlm/models/vista_model.py` (`train()` override keeping frozen encoder in `eval()`), `vista_vlm/models/backbones/dinov2.py` (no-op `set_use_kernels`), and `vista_vlm/training/trainer.py`.
2. **CUDA AMP `BCELoss` crash:** `self.img_bce_loss` failed inside `torch.amp.autocast("cuda")`. Fixed in `vista_vlm/models/vista_model.py` by disabling autocast and clamping `image_score.float().clamp(1e-6, 1.0 - 1e-6)` for the image-level BCE term.

## 2. Controlled Comparison (5 Epochs, Seed 42, RTX 2050)

| Mode | Unfrozen Backbone Params | Epochs Completed | Best Ep | Train Loss (Ep 1 → Ep 5) | Best Val Loss | Duration | Peak VRAM |
|---|---:|---:|---:|---|---:|---:|---:|
| **`frozen_decoder_5ep`** *(default)* | `0` | `5/5` | `3` | `1.7863 → 1.7715` | `1.854659` | **`72.54 s`** | **`310.48 MB`** |
| **`finetune_last2_5ep`** | `3,550,464` (`lr=5e-6`) | `5/5` | `3` | `1.7851 → 1.7712` | `1.854607` | `171.79 s` | `412.49 MB` |

## 3. Honest Evaluation Disclosure

- The diagnostic post-training slice (`list(range(80))` on sorted `test_ds`) contained **only normal `candle` samples** (single class), producing degenerate fallback `auroc=1.0` and `iou/dice=0.0`. Those single-class values are **NOT** reported as real defect-detection accuracy.
- **Decision:** Keep **frozen DINOv2 as default**. Unfreezing the last 2 blocks yielded only `-0.000052` synthetic-augmentation validation loss improvement at **`2.37×`** wall-clock time (`171.79s` vs `72.54s`) and `+102 MB` VRAM.
- Both runs comfortably fit inside the 4 GB RTX 2050 VRAM budget (`< 413 MB` peak).
