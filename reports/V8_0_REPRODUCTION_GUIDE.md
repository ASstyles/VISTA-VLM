# VISTA-VLM V8.0 Reproduction Guide

**Generated:** `2026-12-30T08:29:48Z`

```bash
git checkout v8.0-complete-system-overhaul
pip install -r requirements.txt
pip install -e ".[dev]"

# Verification
python -m ruff check .
python -m pytest tests/ -q --cov=vista_vlm
cd studio && npx tsc --noEmit && npm run build && cd ..

# Hardware profiling
python scripts/profile_inference_v8_0.py --device cuda --warmup 50 --runs 200
python scripts/profile_inference_v8_0.py --device cpu --warmup 5 --runs 15

# Real VisA acquisition & V8.0 leakage-free experiments
python scripts/acquire_datasets.py --audit
python scripts/evaluate_v8_0_clip.py
python scripts/run_v8_0_experiments.py

# Regenerate all 20 evidence reports from JSON artifacts
python scripts/generate_v8_0_reports.py
```
