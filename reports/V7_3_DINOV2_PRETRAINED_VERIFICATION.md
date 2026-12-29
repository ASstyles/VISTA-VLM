# VISTA-VLM V7.3 — Pretrained DINOv2 Verification Report

**Date:** 2026-12-29  
**Source Artifact:** `experiments/v7_3/dinov2_verification.json`  
**Verification Test Suite:** `tests/test_dinov2_pretrained.py` (`7 passed in 10.88s`, offline verified)

---

## 1. Official Checkpoint Identity & Cryptographic Provenance

| Field | Verified Value |
|---|---|
| VISTA-VLM Backbone Key | `dinov2_vits14` |
| Adapter Class | `PretrainedDINOv2Backbone` (`vista_vlm/models/backbones/dinov2.py`) |
| Upstream Implementation | `transformers.Dinov2Model` (`trust_remote_code=False`, `use_safetensors=True`) |
| Official Hugging Face Model ID | `facebook/dinov2-small` |
| Pinned Upstream Revision SHA | `ed25f3a31f01632728cabb09d1542f84ab7b0056` |
| Weight File | `model.safetensors` (`88,249,960` bytes) |
| Expected & Verified SHA-256 | `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1` |
| `sha256_verified` | `true` |
| `weights_status` | `pretrained_verified` |
| Total Parameters | `22,056,576` |
| Default Trainable State | Frozen (`requires_grad=False`, optional `unfreeze_last_n_blocks`) |
| Source Mode (Verification Run) | `huggingface_cache_offline` |

---

## 2. Architecture Validation

| Parameter | Required | Verified (`config.json`) | Match |
|---|---|---|:---:|
| Architecture | DINOv2 ViT-S/14 (`Dinov2Model`) | `["Dinov2Model"]` | `PASS` |
| Embedding dimension (`hidden_size`) | `384` | `384` | `PASS` |
| Transformer depth (`num_hidden_layers`) | `12` | `12` | `PASS` |
| Attention heads (`num_attention_heads`) | `6` | `6` | `PASS` |
| Patch size | `14` | `14` | `PASS` |
| Native image resolution | `518 × 518` | `518` (`37 × 37` patch grid) | `PASS` |
| LayerNorm epsilon | `1e-6` | `1e-6` | `PASS` |
| MLP ratio / SwiGLU | `4` / `false` | `4` / `false` | `PASS` |
| QKV bias | `true` | `true` | `PASS` |
| LayerScale (`layerscale_value`) | Official DINOv2 LayerScale | `1.0` | `PASS` |
| Intermediate extraction blocks | `4, 8, 12` (1-based) | `hidden_states[4, 8, 12]` | `PASS` |

### Why V7.2's Custom Transformer Was NOT Force-Loaded

V7.2's legacy `DINOv2Backbone` omitted **LayerScale (`layer_scale1.lambda1` / `layer_scale2.lambda1`)** parameters, fused QKV projections into a single `nn.Linear(dim, dim * 3)`, and used incompatible state-dict naming. Calling `load_state_dict(..., strict=False)` would silently discard pretrained weights and corrupt representations. V7.3 therefore:
1. Wraps Hugging Face's official `transformers.Dinov2Model` inside `PretrainedDINOv2Backbone`.
2. Explicitly raises `PretrainedWeightsError` if `DINOv2Backbone(pretrained=True)` is called.
3. Explicitly raises `PretrainedWeightsError` on missing weights, incompatible `config.json`, SHA-256 mismatch, or any missing/unexpected/mismatched tensor key.
4. Restricts random initialization to explicit `pretrained=False` calls, tagged `uninitialized_random_test_only`.

---

## 3. Strict Key-Loading Audit

In `transformers 5.27.0`, internal attention projection names (`q_proj`, `k_proj`, `v_proj`, `o_proj`) are remapped automatically from the raw `model.safetensors` keys (`attention.attention.{query,key,value}`, `attention.output.dense`) during `Dinov2Model.from_pretrained()`.

Verified `output_loading_info=True` report:
- **`missing_keys`**: `[]` (0)
- **`unexpected_keys`**: `[]` (0)
- **`mismatched_keys`**: `[]` (0)
- **`error_msgs`**: `[]` (0)

Direct tensor equality checks against raw `safetensors.torch.load_file("model.safetensors")`:
- `encoder.layer.0.attention.q_proj.weight == attention.attention.query.weight`: `True`
- `encoder.layer.0.attention.o_proj.weight == attention.output.dense.weight`: `True`
- `encoder.layer.0.layer_scale1.lambda1 == encoder.layer.0.layer_scale1.lambda1`: `True`
- `embeddings.cls_token == embeddings.cls_token`: `True`
- `layernorm.weight == layernorm.weight`: `True`

---

## 4. Numerical Parity vs Independent Upstream Reference

Compared `PretrainedDINOv2Backbone(attn_implementation="sdpa")` against an independently loaded `transformers.Dinov2Model(attn_implementation="eager")` on identical deterministic input (`torch.manual_seed(42)`, shape `[1, 3, 518, 518]`):

| Output | Tensor Shape | Max Abs Error | Cosine Similarity |
|---|---|---:|---:|
| Block 4 Patch Map | `[1, 384, 37, 37]` | `1.05e-06` | `1.000011` |
| Block 4 CLS | `[1, 384]` | `3.58e-07` | `1.000000` |
| Block 8 Patch Map | `[1, 384, 37, 37]` | `7.39e-06` | `1.000007` |
| Block 8 CLS | `[1, 384]` | `3.13e-07` | `1.000000` |
| Block 12 Patch Map | `[1, 384, 37, 37]` | `1.86e-05` | `1.000011` |
| Block 12 CLS | `[1, 384]` | `2.86e-06` | `1.000000` |
| Final `global_cls` | `[1, 384]` | `7.09e-06` | `1.000000` |

_(Cosine values > 1.0 by ~1e-5 reflect standard IEEE-754 float32 rounding.)_

---

## 5. Offline Cache, Security & Negative-Test Coverage

All 7 tests in `tests/test_dinov2_pretrained.py` passed (`10.88s`):
- `test_random_fallback_explicit_tagging_only`: `PASS`
- `test_legacy_custom_backbone_refuses_pretrained_flag`: `PASS`
- `test_missing_local_checkpoint_fails_closed`: `PASS`
- `test_corrupted_safetensors_fails_sha256`: `PASS`
- `test_incompatible_config_rejected`: `PASS`
- `test_checkpoint_rejects_random_vs_pretrained_status_mismatch`: `PASS`
- `test_pretrained_offline_load_provenance_and_reference_parity`: `PASS`

---

## 6. Downstream Compatibility

Verified compatibility with:
- `NominalMemoryBank` (multi-scale Block 4 + Block 8 concatenation, `768`-dim prototypes)
- `GlobalLocalFusion` (`3 × 384` patch maps & CLS vectors)
- `ProgressiveSegmentationDecoder` (skip connections from blocks 4 & 8)
- `compute_image_anomaly_score()` unified scoring lifecycle
- `save_checkpoint()` / `load_checkpoint()` (preserves `backbone_weights_status`, `backbone_model_id`, `backbone_revision`, `backbone_checkpoint_sha256`, and fails closed on mismatched status).
