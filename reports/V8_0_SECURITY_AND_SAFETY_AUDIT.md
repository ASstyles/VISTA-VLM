# VISTA-VLM V8.0 Security & Functional Safety Audit

**Generated:** `2026-12-30T08:29:48Z`

- **Safety Classification:** Non-safety-related advisory quality inspection software (`RESTRICTED_ADVISORY_ONLY`).
- **No Certification Claimed:** No SIL (IEC 61508) or PL (ISO 13849-1) certification claimed or implied. Must never replace physical emergency stops, light curtains, or safety interlocks.
- **Fail-Closed Dispositions:** `ACCEPT`, `REJECT`, `HOLD`, `QUARANTINE`, `HUMAN_REVIEW`.
- **Weight Integrity:** SHA-256 verification before loading DINOv2 and CLIP weights; `trust_remote_code=False`; safetensors-only for DINOv2.
- **API & Input Security:** Magic-byte validation, 20 MB streaming cap, 25 MP decompression cap, canonical path containment, category regex validation, non-root `Dockerfile` user (`vista:10001`).
