# VISTA-VLM V8.2 Four-Track Architecture

- **Track A — `VISTA-Memory`**: Pretrained `facebook/dinov2-small` (rev `ed25f3a3...`, SHA-256 verified), `[4,8,12]`, 4,000-patch coreset/cat, fast GEMM 3-NN, **RGB Guided Filter**, optional **stride-7 shifted grid**, and **Adaptive ROI 2.0**.
- **Track B — `VISTA-Full`**: Learned multi-category detector with **per-category 4,000-patch `[4,8,12]` memory banks**, FPN H/2+H/4+Sobel edge skips, `CategoryConditioningFiLM`, learnable fusion gate, and verified LoRA adapters (`Transformers 4.x/5.x`).
- **Track C — `VISTA-Verify`**: Optional SHA-256-verified `openai/clip-vit-base-patch16` prompt ensembles (strictly advisory; cosine margins are NOT calibrated probabilities).
- **Track D — `VISTA-Edge`**: Authentic BSD-3-Clause ImageNet-1K pretrained `mobilenet_v3_small` and `resnet18` **STFPM** (Student-Teacher Feature Pyramid Matching) & FPN distillation students.

![Track Comparison](../experiments/v8_2/figures/v8_2_track_comparison.png)
