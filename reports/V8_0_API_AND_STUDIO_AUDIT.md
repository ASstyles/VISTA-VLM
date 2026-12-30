# VISTA-VLM V8.0 FastAPI & Studio Audit

**Generated:** `2026-12-30T08:29:48Z`

- **Version aligned:** `8.0.0` across `vista_vlm/__init__.py`, `pyproject.toml`, `vista_vlm/api/schemas.py`, `studio/src/App.tsx`, `studio/src/components/Navbar.tsx`, `Dockerfile`, and `.github/workflows/ci.yml`.
- **New endpoint:** `POST /verify` for optional Track C (`VISTA-Verify`) advisory CLIP verification returning `advisory_only=true`, `metric_type="cosine_similarity_not_probability"`.
- **Security:** Strict regex `_sanitize_category()` (`^[a-zA-Z0-9_\-]{1,48}$`) on `/inspect` and `/verify`; magic-byte image validation; 20 MB upload cap; Pillow decompression bomb cap; realpath containment on `/inspect/batch`.
- **Studio:** Configurable `VITE_API_BASE_URL`, `V8.0 Industrial Studio` header, `VerifyResponse` + `model_track` types aligned, clean `tsc --noEmit && vite build`.
- **CLIP Prompt Robustness (`experiments/v8_0/clip_verify_eval.json`):**
```json
{
  "selected_suite_from_val_select": "ensemble_winclip_v8",
  "val_select_macro_auroc": {
    "single_template_v74_a": 0.6263,
    "single_template_v74_b": 0.5755,
    "ensemble_industrial_v8": 0.6741,
    "ensemble_winclip_v8": 0.7103
  },
  "test_macro_auroc": {
    "single_template_v74_a": 0.6674,
    "single_template_v74_b": 0.5096,
    "ensemble_industrial_v8": 0.6845,
    "ensemble_winclip_v8": 0.7096
  },
  "single_template_spread_abs": 0.1578,
  "ensemble_spread_abs": 0.0251,
  "zero_shot_12cat_recognition_accuracy": 0.4972
}
```
