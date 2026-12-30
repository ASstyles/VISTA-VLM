# VISTA-VLM V8.1 API & Studio Audit

## Backend Endpoints (`vista_vlm/api/routes.py`)
- `GET /health`, `/health/live`, `/health/ready` — now reports `precision_mode` and `version: 8.1.0`.
- `GET /model/info` — reports truthful `active_track`, `precision_mode`, `checkpoint_path`, `available_tracks`.
- `GET /tracks` (NEW) — lists all three tracks and locally discovered V8.1 checkpoint metadata.
- `GET /datasets/status`, `GET /benchmark/results` (extended with V8.1 JSONs), `POST /inspect`, `POST /verify`, `POST /inspect/batch`, `POST /feedback`.

## Frontend Studio (`studio/`)
- Updated branding to **V8.1 Industrial Studio**.
- Expanded category selector to all 12 VisA + 5 MVTec categories.
- **Removed silent fake offline demo bounding boxes/scores** in `App.tsx`; backend failures now surface an honest `ERROR` / `MODEL_UNAVAILABLE` state routing to human review.
- TypeScript `tsc --noEmit` and Vite production build verified clean.
