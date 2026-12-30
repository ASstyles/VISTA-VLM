# VISTA-VLM V8.0 Model Card

**Document ID:** `V8_0-DOC-CRD-001`  
**Version:** 8.0.0  
**Status:** RESEARCH DEVELOPMENT (NOT INDUSTRIALLY CERTIFIED)  
**Date:** 2026-12-30  

---

## Model Details

- **Model Name:** VISTA-VLM (Vision Intelligence through Spatial and Textual Alignment)
- **Version:** 8.0.0
- **Architecture Overview:** Three cleanly separated, independently evaluated model tracks (`vista_vlm/models/tracks.py`):
  1. **Track A — `VISTA-Memory` (`VISTAMemoryDetector`)**: Non-parametric industrial anomaly detector using official pretrained DINOv2 ViT-S/14 (`facebook/dinov2-small`), multi-layer L2-normalized patch features (`[4, 8, 12]`), approximate greedy k-center coreset (`4,000` patches), mean `3-NN` GEMM search, Gaussian smoothing (`σ=2.5`), and optional 2×2 overlapping high-resolution tiling.
  2. **Track B — `VISTA-Full` (`VISTAFullDetector`)**: Complete learned anomaly architecture wrapping frozen (or last-2-blocks fine-tuned) DINOv2 ViT-S/14, Global-Local FiLM fusion, progressive SE-attention segmentation decoder with lateral skips, optional `HighResRGBSkipEncoder` (`H/2` RGB edge/texture skips), learnable sigmoid memory residual gate (initialized `0.50`), trainable global anomaly head (`scoring_mode="hybrid"`), and neural-vs-memory disagreement uncertainty estimation.
  3. **Track C — `VISTA-Verify` (`VISTAVerifySubsystem`)**: Optional, strictly advisory vision-language verification using official pretrained CLIP ViT-B/16 (`openai/clip-vit-base-patch16`) with multi-template normalized prompt ensembles (`ensemble_winclip_v8`, selected strictly on `val_select`).
- **Pretrained Foundation Checkpoints (SHA-256 Verified, No Silent Random Fallback):**
  - `facebook/dinov2-small` — rev `ed25f3a31f01632728cabb09d1542f84ab7b0056`, `model.safetensors` SHA-256 `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1` (`22M` params, Apache-2.0).
  - `openai/clip-vit-base-patch16` — rev `57c216476eefef5ab752ec549e440a49ae4ae5f3`, `pytorch_model.bin` SHA-256 `ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0` (MIT/OpenAI).
- **License:** MIT License (code only; pretrained weights and public datasets follow their respective licenses).

---

## Real-Data Evaluation Summary (VisA Official 12-Category, Leakage-Free 5-Partition Protocol)

> **Historical Exposure Notice:** All 12 VisA categories were previously reported in V7.4 (`candle`, `capsules`, `pcb1` were used for V7.4 ablation selection). V8.0 isolates selection (`val_select`), calibration (`val_calibration`), threshold tuning (`val_tuning`), and final testing (`test`) via `SplitGuard`, but these categories remain re-evaluated historical public benchmark evidence rather than untouched blind external holdouts.

| Model | Image AUROC | Pixel AUROC | AUPRO | IoU | Dice | FAR |
|---|---:|---:|---:|---:|---:|---:|
| **VISTA-Memory V8.0 (Track A)** | **0.9538** | **0.9842** | **0.9372** | **0.3226** | **0.4734** | **5.68%** |
| PatchCore (fair baseline) | 0.9422 | 0.9606 | 0.8856 | 0.2996 | 0.4499 | 5.77% |
| PaDiM (fair baseline) | 0.7487 | 0.9369 | 0.7157 | 0.1039 | 0.1764 | 50.08% |

- **5-Seed Coreset Stability (Track A, NOT full neural training seeds):** Image AUROC `0.9557 ± 0.0018`, Pixel AUROC `0.9842 ± 0.0008`, AUPRO `0.9378 ± 0.0031`, IoU `0.3229 ± 0.0018`, Dice `0.4732 ± 0.0021`.
- **Track B (`VISTA-Full`, real full `visa/candle` test set):** `frozen_no_skip` (`0.9534` Img / `0.9927` Pix / `0.9765` AUPRO / `0.1852` IoU), `frozen_highres_skip` (`0.9510` / `0.9927` / `0.9768` / `0.1837` IoU), `finetune_last2_highres_skip` (`0.9531` / `0.9929` / `0.9772` / `0.1644` IoU).
- **Track C (`VISTA-Verify`, CLIP ViT-B/16 prompt ensemble selected on `val_select`):** `ensemble_winclip_v8` achieved `0.7103` (`val_select`) / `0.7096` (`test`) macro zero-shot AUROC (vs `0.5096`–`0.6674` single templates). Strictly advisory; raw cosine similarities are **not** calibrated probabilities.
- **High-Resolution Tiling Study (`val_select`, 4 cats):** `hybrid_global_tiled` boosted tiny-defect (`<0.1%`) recall from `50.67%` → `63.90%` and macro IoU from `0.3572` → `0.3952`.
- **RTX 2050 Inference (50 warmup / 200 measured):** Track A pre-cast FP16 `sdpa_precast_fp16_cs4000` achieved **41.73 ms P50 / 69.52 ms P95 (21.72 FPS, 247.26 MB VRAM)** — clearing `<100 ms` P95. Track B achieved `104.75–162.43 ms` P50 / `166.09–166.20 ms` P95.

---

## Intended Use & Safety Classification

- **Classification:** Non-safety-related **advisory** quality inspection software (`RESTRICTED_ADVISORY_ONLY`).
- **Certification Status:** No SIL (IEC 61508) or PL (ISO 13849-1) certification is claimed or implied.
- **Prohibited Use:** Never use as a safety interlock, emergency-stop mechanism, or personnel protection guard.
- **Fail-Closed Dispositions:** `ACCEPT`, `REJECT`, `HOLD`, `QUARANTINE`, `HUMAN_REVIEW`.

---

## Known Limitations

1. **Tiny-defect segmentation gap:** Across all 12 VisA test categories, `3,229` tiny defect regions (`<0.1%` area) accounted for `84.5%` of all defect regions (`46.90%` det recall, `0.0233` mean region IoU vs `100%` recall / `0.6312` IoU on large defects `>5%`).
2. **Dataset coverage:** Only VisA (`CC BY 4.0`) is mounted and verified locally. MVTec AD, BTAD, and MPDD remain unacquired (`Gate B: PARTIAL`).
3. **Selective-risk sample size:** Exact one-sided 95% Clopper-Pearson upper bound `<1%` false-pass risk requires `>=299` independent zero-failure accepted defects per category; VisA's per-category test counts cannot certify this (`Gate D: FAIL`).
4. **No physical industrial pilot:** Site integration and shadow-mode validation have not been executed (`Gate F: BLOCKED`).

See authoritative machine-generated reports under [`reports/V8_0_RELEASE_GATE_MATRIX.md`](../reports/V8_0_RELEASE_GATE_MATRIX.md) and [`reports/V8_0_REAL_DATA_QUALIFICATION.md`](../reports/V8_0_REAL_DATA_QUALIFICATION.md).
