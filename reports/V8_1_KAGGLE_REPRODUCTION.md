# VISTA-VLM V8.1 Kaggle Reproduction Guide (T4 / T4x2)

1. Open Kaggle Notebooks -> **Import Notebook** -> upload `notebooks/cloud/kaggle_v8_1_training.ipynb`.
2. Enable Accelerator: **GPU T4 x2** (or single T4) within free weekly quota.
   - Note: Dual T4 GPUs provide two *separate* 15 GB VRAM pools — they are NOT pooled into 32 GB.
   - `select_training_profile()` automatically uses **FP16** (not BF16) on T4.
3. Run cells 1–9 sequentially. Checkpoints persist under `/kaggle/working/vista_v8_1_runs/`.
4. If the session times out, re-run cell 8 — it automatically detects `last.ckpt` and resumes from exact epoch, optimizer, scheduler, scaler, and RNG states.
5. Verify downloaded artifacts locally:
```bash
python scripts/cloud/verify_artifact.py <downloaded_run_dir>/artifact_manifest.json
python scripts/cloud/validate_checkpoint.py <downloaded_run_dir>/best.ckpt --require-optimizer
```
