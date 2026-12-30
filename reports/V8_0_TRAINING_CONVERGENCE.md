# VISTA-VLM V8.0 Track B (`VISTA-Full`) Training Convergence

**Generated:** `2026-12-30T08:29:48Z` | **Category:** `candle` | **Splits:** `{"train_used": 80, "val_select_normal": 15, "val_select_anomaly": 15, "val_calibration": 50, "val_tuning": 40, "test": 130}`

| Run | Best/Total Ep | Train Loss | Learned Gate | Test ImgAUC | Test PixAUC | Test AUPRO | Test IoU | Test Dice | Ckpt SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `frozen_no_skip` | 4/5 | 1.7952 -> 1.7276 | 0.4961 | 0.9534 | 0.9927 | 0.9765 | 0.1852 | 0.3125 | `acb21fd15f7b` |
| `frozen_highres_skip` | 5/5 | 1.7951 -> 1.7277 | 0.4959 | 0.9510 | 0.9927 | 0.9768 | 0.1837 | 0.3104 | `b574f7cbc7eb` |
| `finetune_last2_highres_skip` | 4/5 | 1.7936 -> 1.6440 | 0.4963 | 0.9531 | 0.9929 | 0.9772 | 0.1644 | 0.2824 | `56b24646343c` |

Training curves saved under `experiments/v8_0/figures/train_full_*.png`.
Note: Training uses synthetic anomaly augmentation on normal `train` images; validation uses REAL normal + anomalous `val_select` samples.
