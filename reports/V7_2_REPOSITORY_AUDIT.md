# VISTA-VLM V7.2 — Full Repository Audit

**Audit Date:** 2026-12-29  
**Repository:** https://github.com/ASstyles/VISTA-VLM  
**Branch Audited:** `v7.2-verified-research-industrial-readiness` (based on `d8599f9`, matching PR #4 merged into `origin/main` at `24c89b3`)  
**Previous Local `main`:** `e7075c0` (13 commits behind `origin/main`)  
**Git Submodules:** None  
**Git Tags:** None  

---

## 1. Repository Architecture Inventory

| Layer | Path | Status | Notes |
|---|---|---|---|
| **Core Model & Backbone** | `vista_vlm/models/vista_model.py`, `backbones/dinov2.py`, `backbones/clip_vision.py`, `memory_bank.py`, `fusion/global_local.py`, `decoder/segmentation.py`, `language_verifier.py`, `pipeline.py` | Verified (with caveat) | V7.2 adds `F.scaled_dot_product_attention` to `dinov2.py`. **Caveat:** `DINOv2Backbone` defaults to `pretrained=False` with an empty `_load_pretrained()` stub. |
| **Calibration & Safety** | `vista_vlm/calibration/conformal.py`, `ood.py`, `selective.py` | Remediated | Finite-sample conformal rank, Ledoit-Wolf OOD, V7.2 strict `target_risk` + Clopper-Pearson + `NO_VALID_OPERATING_POINT` selective engine. |
| **Training Engine** | `vista_vlm/training/trainer.py` | New in V7.2 | Shared multi-epoch memory-first trainer with early stopping, scheduler, grad clipping, curves, and diagnostics. |
| **Data & Provenance** | `vista_vlm/data/mvtec.py`, `visa.py`, `btad.py`, `mpdd.py`, `manifest_manager.py`, `scripts/acquire_datasets.py` | Remediated | Official + 4/5/6-partition modes, strict VisA CSV validation, `mvtec_ad` alias fix. No real external archives mounted (`data/real/` has `.gitkeep` only). |
| **Evaluation & Reports** | `vista_vlm/evaluation/metrics.py`, `benchmark_runner.py`, `historical_comparison.py`, `report_generator.py` | Remediated | Eliminated V7.0==V7.1 alias bug; single-source-of-truth report generator drives Markdown & README. |
| **Inference Profiling** | `vista_vlm/optimization/benchmark.py`, `scripts/profile_inference.py` | Remediated | Component-level cold/warm profiling with CUDA sync support. |
| **REST API** | `vista_vlm/api/app.py`, `routes.py`, `schemas.py` | Verified | All endpoints dynamically report `vista_vlm.__version__` (`7.2.0`). Magic-byte validation, decompression-bomb guard, path traversal guard, fail-closed readiness probe. **Note:** No API auth/rate-limiting layer (advisory internal LAN service; documented). |
| **Frontend (Studio)** | `studio/src/` (React 19, Vite 6, TypeScript 5.8, Tailwind 4) | Verified | `tsc --noEmit` and `npm run build` pass cleanly. No ESLint script configured in `studio/package.json`. |
| **Packaging & Container** | `pyproject.toml`, `Dockerfile`, `.github/workflows/ci.yml` | Hardened | `vista-vlm` `7.2.0` wheel/sdist built and verified. Multi-stage non-root `Dockerfile` updated to V7.2 comment. Docker binary unavailable locally; verified in GitHub Actions. |
| **Tests** | `tests/` (20 test modules, 149 tests) | Passing | All 149 tests passing locally (including 22 new V7.2 regression & lifecycle tests). |

---

## 2. Security, Secret & Hygiene Scan

- **Secret Scan (`vista_vlm/`, `scripts/`, `studio/src/`):** Zero matches for `AKIA`, `ghp_`, `AIza`, `BEGIN .*PRIVATE KEY`, hardcoded `password=`, or unresolved `TODO`/`FIXME`/`HACK`/`XXX`/`NotImplementedError`.
- **`.gitignore` Gaps Fixed in V7.2 Audit:**
  - Added recursive `checkpoints/**/*.pth` and `checkpoints/**/*.pt` (previously only matched top-level `checkpoints/*.pth`, leaving `checkpoints/v7_2/*.pth` untracked).
  - Added `data/real/mvtec/*` and `!data/real/mvtec/.gitkeep`.
  - Added `.env`, `.env.*`, `!.env.example`, and `*.log`.
- **Large Unintended Binaries:** Local 118 MB checkpoints in `checkpoints/v7_2/*.pth` were **never** committed and are now properly ignored.

---

## 3. GitHub Actions CI Audit Findings (Initial Push `64999d8`)

Inspecting GitHub Actions run `52458744046` on commit `64999d8` caught **5 real Ruff lint errors** that blocked the CI workflow (since `ruff` is not installed locally):
1. `scripts/run_v7_qualification.py:43` — unused import `denormalize_image` (`F401`)
2. `scripts/run_v7_qualification.py:187` — unused local `synthetic_gen` (`F841`)
3. `scripts/run_v7_qualification.py:188` — unused local `transform` (`F841`)
4. `scripts/train_and_calibrate.py:18` — unused import `time` (`F401`)
5. `vista_vlm/evaluation/report_generator.py:246` — extraneous `f` prefix (`F541`)

All 5 errors were fixed immediately in the follow-up commit and re-verified on GitHub Actions.

---

## 4. Notable Non-Defect Findings (Documented Honestly)

- **DINOv2 weights:** `pretrained=False` and `_load_pretrained()` is a no-op stub. Official pretrained weights must be integrated before claiming real-world industrial benchmark performance.
- **No ESLint / Mypy configured:** Neither `studio/package.json` (`lint` script absent) nor `pyproject.toml` (`mypy` absent) configures those tools.
- **No API authentication middleware:** Current FastAPI server assumes trusted internal factory network deployment behind reverse proxy/TLS.
- **Historical `checkpoints/*.pth` files:** Pre-existing V7.1 checkpoints from earlier commits remain outside the V7.2 change set to preserve user/repo state.
