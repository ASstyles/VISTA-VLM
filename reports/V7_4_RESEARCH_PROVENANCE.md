# VISTA-VLM V7.4 — Research Provenance & Reproducibility Manifest

| Field | Value |
|---|---|
| Target Version | `7.4.0` |
| Base Commit (`origin/main`) | `7323087bb660a705c75a759bb41c44b5d8630966` (V7.3 PR #6 merge) |
| Development Branch | `v7.4-complete-system-transformation` |
| Primary Experiment ID | `v7_4_real_visa_full12_20261229T165807Z_s42_6a55c2db` |
| DINOv2 Model / Rev / SHA-256 | `facebook/dinov2-small` / `ed25f3a31f01632728cabb09d1542f84ab7b0056` / `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1` |
| CLIP Model / Rev / SHA-256 | `openai/clip-vit-base-patch16` / `57c216476eefef5ab752ec549e440a49ae4ae5f3` / `ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0` |
| VisA Archive SHA-256 | `2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362` (`CC BY 4.0`, `LICENSE-DATASET` SHA-256 `9e5f1b3c610b9c2da5c313bf81d577a7d1acec686bdb0384edefa6df0f90cd94`) |
| Authoritative Reporting Module | `vista_vlm/evaluation/reporting.py` (`v7.4.0`) |
| Real vs Synthetic Separation | Real VisA results stored strictly in `reports/v7_4_qualification/` and `experiments/v7_4/`; synthetic regression fixtures isolated in `data/synthetic_fixtures/`. |
| Working-Tree Flag | Experiment ran prior to final commit (`git_dirty=true`, `is_provisional=true` in provenance metadata; exact code committed on `v7.4-complete-system-transformation`). |

## Exact Reproduction Commands

```bash
# 1. CPU & CUDA environment verification
python -m ruff check .
python -m pytest tests/ -v
cd studio && npx tsc --noEmit && npm run build

# 2. GPU & CPU profiling
.venv-cuda/Scripts/python.exe scripts/profile_inference_v7_4.py --device cuda --warmup 50 --runs 200
python scripts/profile_inference_v7_4.py --device cpu --warmup 5 --runs 15

# 3. Pretrained CLIP multimodal evaluation (360 real VisA images, 12 cats)
python scripts/evaluate_clip_multimodal.py

# 4. Full 12-category real VisA qualification + ablations + 5-seed + figures
.venv-cuda/Scripts/python.exe scripts/run_v7_4_visa_qualification.py
```
