# VISTA-VLM V7.4 — FastAPI Backend & React/TypeScript Studio Audit

## 1. Backend API Hardening (`vista_vlm/api/`)

- **Version consistency:** Eliminated hardcoded `"7.0.0"` defaults in `HealthResponse` and `ModelInfoResponse`; routes report live `vista_vlm.__version__` (`7.4.0`).
- **Live provenance exposure:** `/health`, `/model/info`, and `/inspect` now report `backbone_weights_status`, `clip_verification_status`, `device`, `data_provenance`, and `safety_scope` (`advisory_only_not_sil_or_pl_certified`).
- **Honest verifier identity:** Removed hardcoded `"CLIP ViT-B/16 (Cached Multimodal Ranker)"` label; now reports the real `model_id` and `weights_status` (`pretrained_verified`, `lazy_unloaded`, `disabled`, or `unavailable`), defensively handling mocks without `.verifier`.
- **New endpoint:** Added `GET /datasets/status` returning the live Gate B industrial dataset & license provenance audit.
- **Lazy CLIP loading:** `VISTAInspectionPipeline` configures `LanguageVerifier` with `lazy_load=True` and `allow_unavailable=True` so standard DINOv2 inspections incur zero CLIP overhead when disabled or unavailable.
- **Existing security controls preserved:** Magic-byte validation, 20 MB bounded chunk streaming, Pillow decompression-bomb cap (25 MP), dimensional bounds (`16..4096`), canonical sandboxed `realpath()` containment in `validate_safe_path()`, configurable CORS, non-leaking global exception handler.

## 2. React/TypeScript Studio Remediation (`studio/src/`)

- **Schema alignment (`types.ts`):** Fixed `BoundingBox` mismatch (`area`, `spatial_score` matching Pydantic), added `metric_type`, `verification_weights_status`, `execution_time_ms`, `model_version`, `backbone_weights_status`, `clip_verification_status`, `device`, `data_provenance`, `safety_scope`, and `HealthResponse`.
- **Null-safety fixes (`MetricsGauge.tsx`, `AskVISTA.tsx`):** Resolved **9 `tsc --noEmit` TS18047 errors** where `calibrated_threshold` or `conformal_p_value` being `null` would crash `.toFixed()` at runtime.
- **Status & safety language fixes (`App.tsx`, `VisualInspection.tsx`, `MetricsGauge.tsx`):**
  - Replaced `'ANOMALOUS'` simulation status with backend enum `'ANOMALY_DETECTED'` (while keeping backward compatibility).
  - Replaced `"CONFORMAL CERTIFIED"` / `"Automated Certification"` claims with advisory language (`"NORMAL — ADVISORY (BELOW THRESHOLD)"`, `"Not Safety-Certified"`).
  - Clearly flagged offline backend-unreachable fallback responses as **`OFFLINE DEMO SIMULATION (Not live inference)`** with `operational_state='MODEL_UNAVAILABLE'`, `disposition='HUMAN_REVIEW'`, and `human_review_recommended=true`.
  - Added live provenance & latency banner showing version, DINOv2 status, CLIP status, device, execution time, and advisory scope.
- **Build verification:** `npx tsc --noEmit && npm run build` succeeded (`2079` modules, `dist/assets/index-*.js` built cleanly in `4.26s`).
