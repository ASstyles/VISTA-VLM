# VISTA-VLM V8.2 Reproduction Guide

```bash
git checkout v8.2-autonomous-research-cloud-training
python scripts/cloud/detect_runtime_v8_2.py --output experiments/v8_2/environment.json
python scripts/cloud/prepare_v8_2_training.py --max-test-per-class 20 --max-tune-per-class 12 --max-val-per-class 12
python scripts/run_v8_2_experiments.py --parts 1,2,3,4
python scripts/generate_v8_2_reports.py
python -m pytest tests/test_v8_2_research_and_cloud.py -v
```
