# VISTA-VLM V8.1 Reproduction Guide

```bash
git clone https://github.com/ASstyles/VISTA-VLM.git
cd VISTA-VLM
git checkout v8.1-cloud-training-localization-overhaul
pip install -r requirements.txt
pip install -e ".[dev]"

# Tests & checks
python -m ruff check .
python -m pytest tests/ -q --cov=vista_vlm
cd studio && npx tsc --noEmit && npm run build && cd ..

# Hardware discovery & cloud plan
python scripts/cloud/cloud_environment_report.py --output experiments/v8_1/environment.json
python scripts/cloud/prepare_training.py --config configs/training_v8_1.yaml

# Real V8.1 experiments (requires data/real/visa)
python scripts/run_v8_1_experiments.py --phase all --device cuda
python scripts/profile_inference_v8_1.py --device cuda --warmup 50 --runs 200
python scripts/profile_inference_v8_1.py --device cpu --warmup 5 --runs 20
python scripts/generate_v8_1_reports.py
```
