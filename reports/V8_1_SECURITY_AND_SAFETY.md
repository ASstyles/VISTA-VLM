# VISTA-VLM V8.1 Security & Functional Safety Audit

- **Advisory Only:** Non-safety-related advisory quality inspection software. **NO** SIL (IEC 61508) or PL (ISO 13849-1) certification claimed or implied. Must never replace E-Stops, light curtains, or safety interlocks.
- **Upload Hardening:** 20 MB chunked streaming cap, magic-byte validation, Pillow decompression-bomb cap (25 MP), dimensional bounds `[16..4096]`.
- **Path Traversal Protection:** `validate_safe_path()` enforces `os.path.realpath` containment inside `data/`; regex category sanitization blocks `../` injection.
- **Weight Integrity:** SHA-256 verification before loading DINOv2 (`safetensors`, `trust_remote_code=False`) and CLIP weights.
- **Secrets Hygiene:** No API keys, Kaggle tokens, Google credentials, or large checkpoints committed to Git. `.gitignore` excludes `*.ckpt`, `*.pt`, `*.pth`, and `scratch/`.
