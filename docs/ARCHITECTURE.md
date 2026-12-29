# VISTA-VLM V7.3 System Architecture Specification

**Document ID:** `V7_3-SPEC-ARCH-001`  
**Version:** 7.3.0  
**Status:** ACTIVE  
**Date:** 2026-12-29  

---

## 1. Overview & Core Tenets

VISTA-VLM (**Vision Intelligence through Spatial and Textual Alignment**) V7.3 is an industrial anomaly detection and localization platform engineered around six foundational tenets:
1. **Verified Pretrained Foundation Features**: Uses official pretrained **DINOv2 ViT-S/14** (`facebook/dinov2-small`, pinned revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`, SHA-256 verified `model.safetensors`, `trust_remote_code=False`) wrapped via `PretrainedDINOv2Backbone` with zero silent random fallback.
2. **Decoupled Detection & Semantic Attribution**: Dense anomaly detection is driven by multi-scale patch features from DINOv2 (blocks 4, 8, 12), while semantic candidate identification and operator explanations are governed by a vision-language verifier (CLIP ViT-B/16).
3. **Reference-Calibrated Spatial Guidance**: Neural convolutional upsampling is grounded by a non-parametric nominal memory bank scaled via fixed training normal distribution parameters ($\text{min}, \text{median}, \text{MAD}, p_{95}, p_{99}, \text{scale\_range}$), eliminating destructive per-image min-max distortion.
4. **Multi-Scale Spatial-Semantic Harmony**: Intermediate representations from early layers (Block 4) and semantic abstractions from deep layers (Block 8, 12) are fused via global FiLM conditioning and progressive convolutional decoding with Squeeze-and-Excitation (SE) channel attention and lateral skips.
5. **Unified Scoring & Finite-Sample Conformal Calibration**: Identical `compute_image_anomaly_score()` runs across training, validation, conformal calibration, and deployed inference (`w_mem=0.40, w_spatial=0.30, w_head=0.30`). Predictions carry split-conformal finite-sample guarantees, Mahalanobis OOD screening, and risk-constrained selective policies (`NO_VALID_OPERATING_POINT` fails closed).
6. **Immutable Research Provenance**: Every experiment records 24 machine-verifiable fields via `vista_vlm/utils/provenance.py`, separating model commit, evaluation commit, backbone revision/SHA-256, dataset manifest hash, and Git cleanliness.

---

## 2. Component Specifications

### 2.1 Visual Foundation Encoder (V7.3)
- **Backbone**: Official `facebook/dinov2-small` (`transformers.Dinov2Model`, SDPA attention, LayerScale included).
- **Parameters**: `22,056,576` (Frozen by default, `requires_grad = False`; optional partial unfreezing via `unfreeze_last_n_blocks`).
- **Input Dimension**: $B \times 3 \times 518 \times 518$.
- **Patch Size**: $14 \times 14$ pixels.
- **Spatial Grid**: $37 \times 37 = 1,369$ patch tokens + 1 CLS token.
- **Intermediate Taps**: Transformer blocks 4, 8, and 12 (1-based `hidden_states[4, 8, 12]`).
- **Output Tensors**:
  - `patch_features`: 3 spatial feature maps $[B, 384, 37, 37]$.
  - `cls_features`: 3 global tokens $[B, 384]$.
  - `global_cls`: Final LayerNorm'd CLS vector $[B, 384]$.

### 2.2 Nominal Coreset Memory Bank & Reference Calibration
- **Coreset Reduction**: Supports Exact Greedy $k$-Center, Approximate Greedy $k$-Center (JL random projection $D \to 64$), k-Means++, Uniform, and Random.
- **Reference Distribution Calibration**: Fixed reference statistics computed on training normal patches:
  $$s_{\text{cal\_mem}} = \text{clamp}\left(\frac{D(x) - \text{ref\_min}}{\text{ref\_scale}}, 0.0, 1.0\right)$$
- **Spatial Residual Fusion**:
  $$M_{\text{final}} = (1 - w_{\text{mem}}) \cdot M_{\text{neural}} + w_{\text{mem}} \cdot M_{\text{memory}} \quad (w_{\text{mem}} = 0.65)$$

### 2.3 Unified Image-Level Anomaly Discrimination (`compute_image_anomaly_score`)
Combines calibrated exponential memory score (`0.40`), top-$k$ spatial pooling (`0.30`, $k = \max(1, 0.005 \cdot H \cdot W)$), and global CLS anomaly head (`0.30`):
$$S_{\text{image}} = 0.40 \cdot s_{\text{mem,exp}} + 0.30 \cdot s_{\text{topk}} + 0.30 \cdot s_{\text{head}}$$

### 2.4 Progressive Segmentation Decoder with SE Attention
- **Lateral Skips**: Direct projections from intermediate layers to restore high-frequency boundary details:
  - Skip 8: $384 \to 128$ channels at $37 \times 37$
  - Skip 4: $384 \to 64$ channels at $74 \times 74$
- **Channel Attention**: Squeeze-and-Excitation (SE) blocks on each convolutional stage adaptively recalibrating channel weights.
- **Stage Resolutions**:
  - Stage 1: $256 \to 128$ channels, upsample to $74 \times 74$
  - Stage 2: $128 \to 64$ channels, upsample to $148 \times 148$
  - Stage 3: $64 \to 32$ channels, upsample to $296 \times 296$
  - Stage 4: $32 \to 16$ channels, upsample to $518 \times 518$
- **Auxiliary Heads**: Intermediate deep supervision heads at $148 \times 148$ and $296 \times 296$ preventing gradient decay.

### 2.5 Multi-Task Loss Formulation
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{focal}} + \lambda_D \mathcal{L}_{\text{dice}} + \lambda_T \mathcal{L}_{\text{tversky}} + \lambda_B \mathcal{L}_{\text{sobel}} + \lambda_{\text{aux}} \mathcal{L}_{\text{aux}} + \lambda_I \mathcal{L}_{\text{image}}$$
- **Binary Focal Loss**: $\alpha=0.75, \gamma=2.0$ for extreme foreground/background pixel imbalance.
- **Soft Dice Loss**: Stabilizes binary contour convergence.
- **Tversky Asymmetric Loss**: $\alpha=0.7, \beta=0.3$ penalizing false negatives on micro-cracks ($<0.1\%$ image area).
- **Sobel Boundary Loss**: Differentiable edge gradient matching forcing crisp boundary transitions.
