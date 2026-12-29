# VISTA-VLM V7.3 — Qualification Report

**Date:** 2026-12-29  
**Version:** `7.3.0`  
**Branch:** `v7.3-pretrained-dinov2-realdata-accuracy`  
**Primary Artifacts:**
- `experiments/v7_3/dinov2_verification.json`
- `experiments/v7_3/inference_profile.json`
- `experiments/v7_3/ablation_synth_bottle_v2.json`
- `data/manifests/real/visa_acquisition_manifest.json`
- `reports/v7_3_qualification/v7_3_real_visa_pilot_s42.json` (**provisional**, `git_dirty=true`, `is_real=true`)

---

## 1. Executive Summary

VISTA-VLM V7.3 fundamentally resolves V7.2's three largest scientific credibility gaps:
1. **Authentic Pretrained DINOv2 ViT-S/14** (`facebook/dinov2-small`, pinned revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`, SHA-256 `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`, `22,056,576` params, `0` missing / `0` unexpected keys, `cos >= 1.00000` parity vs independent eager reference, zero silent random fallback).
2. **Genuine Official Industrial Dataset Acquired & Validated** (**VisA `VisA_20220922`**: `12/12` categories, `10,821` real images, `1,200` masks, `0` corrupt/missing, `CC BY 4.0`, official `split_csv/1cls.csv`) — uncovering and fixing a critical silent mask-zeroing bug (`transforms.py`) for discrete instance-ID PNGs.
3. **Real Algorithmic & Performance Gains Measured:**
   - Memory calibration fix (`exp_monotonic`) + per-block L2 normalization eliminated saturation collapse (`IoU 0.0000 -> 0.3559`, `AUPRO 0.9828 -> 0.9937` on synthetic `bottle` ablation).
   - Pretrained SDPA cut CPU P50 by **38.44%** vs eager (`1165.65 -> 717.61 ms`) and P95 by **14.0%** vs V7.2 (`914.08 -> 786.14 ms`) with exact numerical parity (`cos = 1.000001`).

At the same time, V7.3 **honestly keeps failed/blocked gates failed/blocked**: the 3-category real VisA CPU pilot (`N_train=30`, 2 epochs) beats `AUPRO >= 0.92` (`0.9430`), while Image AUROC (`0.8933`), Pixel AUROC (`0.9803`), IoU (`0.1963`), Dice (`0.3249`), and FAR (`18.33%`) remain below final targets, Gate D fails under strict risk bounds, and CPU P95 (`786.14 ms`) fails `< 100 ms`.

---

## 2. Release Gate Matrix

See [V7_3_RELEASE_GATE_MATRIX.md](V7_3_RELEASE_GATE_MATRIX.md).

---

## 3. Exact Reproduction Commands

```bash
# 1. Verify official pretrained DINOv2 offline loading & parity
python -m pytest tests/test_dinov2_pretrained.py -v

# 2. Audit acquired real datasets
python scripts/acquire_datasets.py --audit

# 3. Profile authentic pretrained DINOv2 single-image latency
python scripts/profile_inference_v7_3.py

# 4. Run controlled single-factor ablation (isolated synthetic bottle)
python scripts/run_v7_3_ablations.py --dataset mvtec --category bottle --max-train 20 --max-tune 16 --max-test 40 --output experiments/v7_3/ablation_synth_bottle_v2.json

# 5. Reproduce real VisA 3-category pilot (requires VisA extracted in data/real/visa/)
python scripts/run_v7_3_qualification.py --mode real_visa --categories candle,capsules,pcb1 --epochs 2 --seed 42 --max-train 30 --max-cal 24 --max-tune 24 --max-test 40 --output-json v7_3_real_visa_pilot_s42.json
```

---

## 4. Detailed Companion Reports

1. [V7_3_FORENSIC_AUDIT.md](V7_3_FORENSIC_AUDIT.md)
2. [V7_3_DINOV2_PRETRAINED_VERIFICATION.md](V7_3_DINOV2_PRETRAINED_VERIFICATION.md)
3. [V7_3_REAL_DATA_QUALIFICATION.md](V7_3_REAL_DATA_QUALIFICATION.md)
4. [V7_3_DETECTION_ACCURACY.md](V7_3_DETECTION_ACCURACY.md)
5. [V7_3_ABLATION_STUDY.md](V7_3_ABLATION_STUDY.md)
6. [V7_3_INFERENCE_PERFORMANCE.md](V7_3_INFERENCE_PERFORMANCE.md)
7. [V7_3_RESEARCH_PROVENANCE.md](V7_3_RESEARCH_PROVENANCE.md)
8. [V7_3_DOCUMENTATION_AUDIT.md](V7_3_DOCUMENTATION_AUDIT.md)
9. [V7_3_RELEASE_GATE_MATRIX.md](V7_3_RELEASE_GATE_MATRIX.md)
10. [V7_3_FINAL_VERIFICATION.md](V7_3_FINAL_VERIFICATION.md)
