# VISTA-VLM V8.0 Foundation Model Integrity Verification

**Generated:** `2026-12-30T08:29:48Z`

## DINOv2 ViT-S/14 (`facebook/dinov2-small`)
- **Revision:** `ed25f3a31f01632728cabb09d1542f84ab7b0056`
- **Checkpoint SHA-256:** `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`
- **SHA-256 Verified:** `True`
- **Weights Status:** `pretrained_verified`
- **Source Mode:** `huggingface_cache_offline`
- **Loading Check:** `missing_keys=[]`, `unexpected_keys=[]`

## CLIP ViT-B/16 (`openai/clip-vit-base-patch16`)
- **Revision:** `57c216476eefef5ab752ec549e440a49ae4ae5f3`
- **Checkpoint SHA-256:** `ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0`
- **SHA-256 Verified:** `True`
- **Weights Status:** `pretrained_verified`
- **Tokenizer:** `CLIPTokenizer`
- **Loading Check:** `missing_keys=[]`, `unexpected_keys=[]`

Silent fallback to random initialization is disabled for both foundation models. Random initialization (`pretrained=False`) is permitted strictly in isolated unit tests and tagged `uninitialized_random_test_only`.
