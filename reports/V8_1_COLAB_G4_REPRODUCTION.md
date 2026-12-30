# VISTA-VLM V8.1 Google Colab G4 Reproduction Guide

1. Open `notebooks/cloud/colab_g4_v8_1_training.ipynb` in Google Colab.
2. Select an already-entitled GPU runtime (do NOT upgrade or purchase compute; if G4 is unavailable without payment, use an entitled T4/L4 or Kaggle).
3. Cell 1 verifies the actual attached GPU, VRAM, compute capability, and BF16 support.
4. Set `MOUNT_DRIVE = True` in Cell 2 only if you want persistent checkpoints on your authorized Google Drive.
5. Cell 6 benchmarks FP32 vs FP16 vs BF16 numerical parity and throughput on the actual hardware.
6. Cells 7–9 train unified 12-category `VISTA-Full` (plus optional LoRA & partial fine-tuning), export lightweight `.pth` weights, and verify `artifact_manifest.json`.
