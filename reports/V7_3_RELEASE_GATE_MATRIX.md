# VISTA-VLM V7.3 — Release Gate Matrix

**Date:** 2026-12-29  
**Source Artifacts:** `reports/v7_3_qualification/v7_3_real_visa_pilot_s42.json`, `experiments/v7_3/inference_profile.json`, `experiments/v7_3/dinov2_verification.json`, `data/manifests/real/visa_acquisition_manifest.json`.  
**Provenance Note:** Real VisA pilot is marked **provisional** (`git_dirty=true`) because it ran before committing V7.3 changes.

| Gate | Requirement | Status | Measured Evidence |
|---|---|:---:|---|
| **Gate A** | Engineering, software tests, packaging & CI | `PASS` _(pending final CI push)_ | Ruff 0 errors, Studio `tsc && vite build` clean, DINOv2 verification `7/7`, provenance/datasets `10/10`, full local pytest & CI run next. |
| **Gate B** | Genuine industrial dataset acquisition & validation | **`PARTIAL`** | **VisA (`VisA_20220922`)** acquired, verified (`12/12` cats, `10,821` imgs, `1,200` masks, `0` corrupt/missing, `CC BY 4.0`, SHA-256 `2eb8690c...`). **MVTec AD** (HTTP 404 / reg required), **BTAD** (DNS fail), **MPDD** (manual GitHub download) remain unacquired. |
| **Gate C** | Detection & localization on real industrial data | **`FAIL`** | Real VisA 3-cat pilot (`candle`, `capsules`, `pcb1`, `N_train=30`, pretrained DINOv2): **AUPRO `0.9430 >= 0.92` (PASS)**; missed Image AUROC (`0.8933 < 0.98`), Pixel AUROC (`0.9803 < 0.99`), IoU (`0.1963 < 0.68`), Dice (`0.3249 < 0.80`), FAR (`18.33% > 5%`). |
| **Gate D** | Independent selective-risk validation | **`FAIL`** | Strict policy returned `NO_VALID_OPERATING_POINT` on `candle` and `capsules`; `pcb1` had `0/20` FP (`ub95=13.91%`, far below `N>=299` required for `<1%` @ 95% confidence). |
| **Gate E** | Inference performance (`< 100 ms` P95 target HW) | **`FAIL`** | Pretrained SDPA CPU warm P50 **`717.61 ms`**, P95 **`786.14 ms`** (`1.38 FPS`, down from V7.2 `914.08 ms`). GPU (RTX 2050 4 GB lacks CUDA wheel in Py 3.14), ONNX, TensorRT = `NOT RUN`. |
| **Gate F** | Physical industrial pilot | **`BLOCKED`** | Requires partner facility camera/PLC integration and shadow-mode validation. |
| **Gate G** | Functional safety boundary maintained | **`RESTRICTED_ADVISORY_ONLY`** | Non-safety-related advisory quality inspection software. No SIL (IEC 61508) or PL (ISO 13849-1) certification claimed. |
