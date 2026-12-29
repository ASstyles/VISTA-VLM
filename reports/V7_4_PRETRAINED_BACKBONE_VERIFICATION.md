# VISTA-VLM V7.4 — Pretrained DINOv2 Backbone Verification

## 1. Verified Backbone Identity & Integrity

| Field | Value |
|---|---|
| Model ID | `facebook/dinov2-small` |
| Upstream Class | `transformers.Dinov2Model` |
| Pinned Revision | `ed25f3a31f01632728cabb09d1542f84ab7b0056` |
| Format | `model.safetensors` (`trust_remote_code=False`) |
| SHA-256 | `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1` |
| SHA-256 Verified | `True` (checked before load) |
| Weights Status | `pretrained_verified` |
| Parameters | `22,056,576` |
| Architecture | ViT-S/14 (`embed_dim=384`, `depth=12`, `num_heads=6`, `patch_size=14`) |
| Intermediate Blocks | `[4, 8, 12]` (`37×37` spatial grid at `518×518`) |
| Loading Errors | `missing_keys=[]`, `unexpected_keys=[]`, `mismatched_keys=[]`, `error_msgs=[]` |

## 2. Numerical Reference Parity (SDPA vs Eager Reference)

Source: `experiments/v7_3/dinov2_verification.json`

| Layer | Patch Shape | Patch Max Abs Error | Patch Cosine Sim | CLS Max Abs Error | CLS Cosine Sim |
|---|---|---:|---:|---:|---:|
| **Block 4** | `[1, 384, 37, 37]` | `1.05e-06` | `1.000011` | `3.58e-07` | `1.000000` |
| **Block 8** | `[1, 384, 37, 37]` | `7.39e-06` | `1.000007` | `3.13e-07` | `1.000000` |
| **Block 12** | `[1, 384, 37, 37]` | `1.86e-05` | `1.000011` | `2.86e-06` | `1.000000` |
| **Global CLS** | `[1, 384]` | — | — | `7.09e-06` | `1.000000` |

## 3. Fail-Closed Guarantees & Regression Tests

- Defaults to `pretrained=True` with **no silent random fallback**.
- Legacy `DINOv2Backbone` rejects `pretrained=True` and tags `pretrained=False` explicitly as `uninitialized_random_test_only`.
- Negative tests in `tests/test_dinov2_pretrained.py` verify rejection of missing directories, corrupted safetensors, wrong SHA-256 hashes, incompatible configs, and checkpoint status mismatches.
- Offline loading verified from local Hugging Face cache (`source_mode="huggingface_cache_offline"`).
- Controlled training modes implemented in `VISTATrainer`: frozen backbone (default) and optional `unfreeze_last_n_blocks` with differential `backbone_lr`, mixed precision, and gradient accumulation.
