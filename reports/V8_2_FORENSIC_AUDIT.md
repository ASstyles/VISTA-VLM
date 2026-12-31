# VISTA-VLM V8.2 Forensic Audit of V8.1

**Date:** 2026-12-31T17:28:16Z | **Commit:** `ca0c20f8a2cbeb36a2374ded9da4aedae5522d72` | **Dirty:** `True`

| # | Severity | V8.1 Weakness | Root Cause Found in Code | V8.2 Remediation |
|---|---|---|---|---|
| 1 | **CRITICAL** | Unfair Track A (1,404) vs Track B (240) comparison | Separate runners built distinct test subsets | Locked single canonical manifest (`visa_v8_2_canonical_benchmark.json`, `test_ids_sha256=e1ad8a3c610d...`) |
| 2 | **CRITICAL** | `VISTA-Full` only used `[4,8]` (768-d) & 1 single 2,000-patch bank for 12 cats | `compute_memory_guide()` hardcoded `[0,1]` (166 patches/cat!) and used slow `torch.cdist()` | Added full `[4,8,12]` (1152-d) guide + **per-category 4,000-patch bank swapping** + **fast GEMM k-NN** in `memory_bank.py` |
| 3 | **CRITICAL** | `VISTATinyStudent` failed (`0.5156` Img AUROC, `0.0100` IoU) | 176K-param randomly initialized CNN from scratch trained on 144 images | Built Track D `VISTA-Edge` with **BSD-3-Clause ImageNet-1K pretrained `mobilenet_v3_small` & `resnet18` STFPM** |
| 4 | **HIGH** | Tiny-defect IoU stuck at `0.0259` despite `0.9866` Pixel AUROC | 14px ViT stride + `sigma=2.5` blur + single global threshold dilates 5×5px defects into ~30×30px blobs | Implemented `localization_v8_2.py`: **RGB Guided Filter**, **half-patch shifted stride-7 grid**, **layer weighting**, **peak-relative hysteresis** |
| 5 | **HIGH** | Adaptive ROI worst-case P95 hit `305.74 ms` | Sequential `batch=1` ROI loop with unaligned zoom baseline | Built `AdaptiveROIRefinerV2`: **batched GPU ROI pass**, IoU suppression, uncertainty expansion, median score alignment, early exit |
| 6 | **MEDIUM** | Historical provenance referenced V8.0 commit `f9b9423...` | Reports run before committing | Explicit live `get_git_commit()` & `is_git_dirty()` recorded in every V8.2 JSON artifact |
