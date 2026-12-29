# VISTA-VLM V7.3 Training, Memory Fitting & Calibration Guide

**Document ID:** `V7_3-DOC-TRN-001`  
**Version:** 7.3.0  
**Status:** ACTIVE  
**Date:** 2026-12-29  

---

## 1. Overview of V7.3 Training Paradigm

VISTA-VLM V7.3 uses a centralized memory-first multi-epoch training engine (`vista_vlm/training/trainer.py`, `VISTATrainer`):
1. **Verified Pretrained Backbone (Frozen by Default)**: Loads authentic `facebook/dinov2-small` (`ed25f3a31f`, SHA-256 verified). Optional controlled partial unfreezing is supported via `unfreeze_last_n_blocks` with differential `backbone_lr` (default `1e-5` vs decoder `1e-4`).
2. **Memory-First Initialization**: Fits the nominal coreset memory bank ($M = 1,500$ prototypes, Blocks 4 & 8) on normal training samples **before** neural optimization so training loss, validation, calibration, and deployed inference share identical `compute_image_anomaly_score()` formulations.
3. **Resource-Safe Execution (4 GB VRAM / CPU)**: Supports `batch_size = 1` with `grad_accum_steps = 4`, optional CUDA AMP, early stopping, cosine/step/plateau LR scheduling, gradient clipping, and best-checkpoint restoration strictly from disjoint `val_selection`.

---

## 2. Unified Loss Formulation & Hyperparameters

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{focal}}(M_{\text{pred}}, M_{\text{gt}}) + \lambda_D \mathcal{L}_{\text{dice}}(M_{\text{pred}}, M_{\text{gt}}) + \lambda_B \mathcal{L}_{\text{boundary}}(M_{\text{pred}}, M_{\text{gt}}) + \lambda_{\text{aux}} \mathcal{L}_{\text{aux}} + \lambda_I \mathcal{L}_{\text{bce}}(S(x), y)$$

| Hyperparameter | Default Value | Description |
| :--- | :---: | :--- |
| `learning_rate` | `1e-4` | AdamW optimizer learning rate |
| `weight_decay` | `1e-4` | L2 weight regularization |
| `batch_size` | `4` | Training batch size |
| `image_size` | `518` | Input resolution ($37 \times 37$ tokens for patch size 14) |
| `lambda_dice` | `1.0` | Weight for Smooth Soft Dice segmentation loss |
| `lambda_boundary` | `0.5` | Weight for differentiable Sobel Edge Boundary Loss |
| `lambda_aux` | `0.3` | Weight for intermediate deep supervision heads |
| `lambda_image` | `0.5` | Weight for global image-level Binary Cross-Entropy loss |
| `synthetic_prob` | `0.5` | Probability of injecting synthetic anomaly per training sample |
| `coreset_size` | `1500` | Target number of nominal prototype vectors in memory bank |
| `w_memory` | `0.5` | Memory-guided spatial residual weighting parameter |

---

## 3. End-to-End Training and Calibration Command

```bash
python scripts/train_and_calibrate.py \
  --category bottle \
  --epochs 5 \
  --batch_size 4 \
  --lr 1e-4 \
  --alpha 0.05
```

### Script Execution Stages:
1. **Nominal Image Loading**: Loads flawless reference images from the training directory.
2. **Neural Decoder Fine-Tuning**: Trains the progressive SE decoder using procedural CutPaste and Perlin anomaly masks with Sobel boundary loss.
3. **Coreset Memory Fitting**: Calls `model.fit_memory_bank(train_loader, max_patches=1500)` to populate the reference patch matrix.
4. **Checkpoint Serialization**: Persists model weights, architecture hyperparameters, and the `memory_bank` tensor to `checkpoints/vista_mvtec_{category}.pth`.
5. **Split Conformal Calibration**: Computes non-conformity scores and conformal threshold $\hat{q}$ on held-out normal images, outputting `checkpoints/calibration_mvtec.json`.
6. **Mahalanobis OOD Fitting**: Fits nominal feature mean $\boldsymbol{\mu}$ and Ledoit-Wolf covariance matrix $\mathbf{\Sigma}^{-1}$, outputting `checkpoints/ood_mvtec.json`.
