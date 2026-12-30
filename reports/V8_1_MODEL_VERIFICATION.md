# VISTA-VLM V8.1 Model & Pretrained Weights Verification

| Component | Model ID | Pinned Revision | Weights SHA-256 | Status |
|---|---|---|---|---|
| **DINOv2 ViT-S/14** | `facebook/dinov2-small` | `ed25f3a31f01632728cabb09d1542f84ab7b0056` | `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1` | `pretrained_verified` (safetensors, `trust_remote_code=False`, missing=0, unexpected=0) |
| **CLIP ViT-B/16** | `openai/clip-vit-base-patch16` | `57c216476eefef5ab752ec549e440a49ae4ae5f3` | `ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0` | `pretrained_verified` (strict config & SHA-256 verified) |

Checkpoint integrity is verified via `scripts/cloud/validate_checkpoint.py` (finite weights check, required provenance keys, tensor counts) and `scripts/cloud/verify_artifact.py`.
