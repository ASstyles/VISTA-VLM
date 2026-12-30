# VISTA-VLM V8.1 Track B Unified Training Convergence (12 VisA Categories)

**Hardware:** `NVIDIA GeForce RTX 2050` (4.0 GB VRAM) | **Precision:** `bf16` | **Split:** `{'train_12cat_normal': 144, 'val_select_12cat_balanced': 96, 'val_tuning_12cat_balanced': 144, 'test_12cat_balanced': 240}`

## Key Breakthrough vs V8.0
In V8.0, `VISTA-Full` was trained only on `candle` and `train_loss_seg` stalled at `1.495 → 1.491` because Dice/Tversky gradients fought a detached memory-bank baseline. V8.1 fixed gradient flow via neural-direct supervision, `FocalTverskyLoss`, FPN H/2+H/4+Sobel skips, and `CategoryConditioningFiLM` across **all 12 VisA categories**.

## Results Table (Real 12-Category Held-Out Test Evaluation)

| Run | Trainable Params | Best/Total Ep | Macro Img AUROC | Pixel AUROC | AUPRO | IoU | Dice | Tiny Recall | Peak VRAM | Duration |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `frozen_no_skip_s42` | 2,073,909 | 3/6 | 0.9158 | 0.9074 | 0.8622 | 0.2091 | 0.3459 | 39.30% | 383.6 MB | 515.0s |
| `frozen_fpn_catcond_s42` | 2,102,918 | 5/6 | 0.9217 | 0.9056 | 0.8631 | 0.2063 | 0.3420 | 42.10% | 546.3 MB | 598.6s |
| `frozen_fpn_catcond_s43` | 2,102,918 | 6/6 | 0.9133 | 0.9048 | 0.8609 | 0.2085 | 0.3451 | 37.90% | 662.3 MB | 2911.4s |
| `frozen_fpn_catcond_s44` | 2,102,918 | 6/6 | 0.9200 | 0.9035 | 0.8614 | 0.2104 | 0.3476 | 38.18% | 662.4 MB | 576.4s |
| `lora_r8_fpn_catcond_s42` (0 LoRA — pre-fix!) | 2,102,918 | 5/6 | 0.9133 | 0.9056 | 0.8606 | 0.2090 | 0.3458 | 36.78% | 778.3 MB | 656.3s |
| `finetune_last2_fpn_catcond_s42` | 5,653,382 | 5/6 | 0.9192 | 0.9056 | 0.8624 | 0.2084 | 0.3449 | 39.72% | 882.9 MB | 842.5s |
| `lora_r8_fixed_fpn_catcond_s42` (49,152 LoRA, `train_v8_1.py`) | 2,152,070 | 3/6 | 0.8802 (val) | 0.9874 (val) | 0.9177 (val) | 0.2749 (val) | 0.4313 (val) | 41.67% (val) | 451.0 MB | 481.3s |

![Unified Training Curves](../experiments/v8_1/figures/v8_1_unified_training_curves.png)
