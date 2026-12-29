# VISTA-VLM V7.4 — Security, Supply-Chain & Functional Safety Audit

## 1. Functional Safety Boundary (Gate G: `RESTRICTED_ADVISORY_ONLY`)

- VISTA-VLM V7.4 is strictly **non-safety-related advisory quality inspection software**.
- No SIL (IEC 61508) or PL (ISO 13849-1) certification is claimed or implied.
- It must never replace emergency stops (E-Stops), certified safety interlocks, light curtains, or independent machinery protection controllers.
- Operational dispositions remain deterministic and auditable: `ACCEPT`, `REJECT`, `HOLD`, `QUARANTINE`, `HUMAN_REVIEW`.
- Fail-closed behavior: uncalibrated, OOD, low-confidence, corrupt-input, or backend-unreachable states never silently produce `ACCEPT`.
- Physical PLC/camera integration remains `BLOCKED` (Gate F) pending independent site validation.

## 2. Supply-Chain & Model Checkpoint Security

- **DINOv2 (`facebook/dinov2-small`):** Pinned revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`, safetensors-only, SHA-256 verified BEFORE loading, `trust_remote_code=False`, zero missing/unexpected/mismatched keys.
- **CLIP (`openai/clip-vit-base-patch16`):** Pinned revision `57c216476eefef5ab752ec549e440a49ae4ae5f3`, SHA-256 `ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0` verified BEFORE loading `pytorch_model.bin`, `trust_remote_code=False`, zero missing/unexpected/mismatched keys. (Upstream repo ships `pytorch_model.bin`, not `model.safetensors`; SHA-256 pinning mitigates tampering.)
- **No silent random fallback** in either backbone when `pretrained=True`.
- **No secrets or real datasets in Git or Docker image:** `.gitignore` excludes `.env*`, `.venv-cuda/`, `checkpoints/**/*.pth`, `data/real/*` (except `.gitkeep`), `data/raw/*`, `*.safetensors`, `*.onnx`.

## 3. Container Hardening (`Dockerfile`)

- Multi-stage build (`python:3.11-slim AS builder` / `AS runtime`).
- Dedicated non-root user `vista` (UID/GID `10001`).
- Writable mountable Hugging Face cache directory: `HF_HOME=/app/.cache/huggingface`.
- `TOKENIZERS_PARALLELISM=false`, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONUNBUFFERED=1`.
- Liveness healthcheck polling `/health/live`.
- Real datasets and large checkpoints are excluded from the container image.
