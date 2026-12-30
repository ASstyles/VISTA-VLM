# VISTA-VLM V8.0 Three-Track Architecture

**Generated:** `2026-12-30T08:29:48Z` | **Version:** `8.0.0`

VISTA-VLM V8.0 enforces strict separation between three distinct model tracks (`vista_vlm/models/tracks.py`):

## Track A — `VISTA-Memory` (`VISTAMemoryDetector`)
- **Type:** `non_parametric_memory_bank`
- **Backbone:** Official pretrained DINOv2 ViT-S/14 (`facebook/dinov2-small`, pinned revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`, SHA-256 verified)
- **Representation:** Multi-layer patch extraction (blocks `[4, 8, 12]`), per-layer L2 normalization, concatenation
- **Memory & Search:** Approximate greedy k-center coreset (`4,000` patches), fast GEMM Euclidean k-NN (pre-cast FP16 on CUDA)
- **Post-Processing:** Configurable Gaussian smoothing / bilateral filtering, overlapping 2x2 high-res tiling option, connected-component min-area cleanup
- **Calibration:** Finite-sample Split Conformal Prediction (`alpha=0.05`) on `val_calibration`

## Track B — `VISTA-Full` (`VISTAFullDetector`)
- **Type:** `learned_model_checkpoint`
- **Backbone:** Frozen (or optionally last-N-blocks fine-tuned) pretrained DINOv2 ViT-S/14
- **Fusion:** Multi-scale Global-Local FiLM feature conditioning + learnable sigmoid memory residual gate (initialized `0.50`, eliminating V7.4's `0.85` gradient starvation)
- **High-Resolution Branch:** Lightweight `HighResRGBSkipEncoder` extracting `H/2` (`259×259`) edge/texture features directly from RGB to recover sub-patch (`<14×14` px) defects
- **Heads:** Progressive SE-attention segmentation decoder (pixel logits + deep supervision aux heads) + trainable global classification head (`scoring_mode="hybrid"`)
- **Uncertainty:** Neural-vs-memory spatial disagreement map

## Track C — `VISTA-Verify` (`VISTAVerifySubsystem`)
- **Type:** Optional, strictly advisory vision-language verification (`advisory_only=True`)
- **Model:** Official pretrained CLIP ViT-B/16 (`openai/clip-vit-base-patch16`, pinned revision `57c216476eefef5ab752ec549e440a49ae4ae5f3`, SHA-256 verified)
- **Prompting:** Multi-template normalized prompt ensembles (`ensemble_industrial_v8`, `ensemble_winclip_v8`) selected strictly on `val_select`
- **Independence:** Tracks A and B operate cleanly when CLIP is disabled or unavailable. All scores are raw cosine similarities in `[-1, 1]`, never calibrated probabilities.
