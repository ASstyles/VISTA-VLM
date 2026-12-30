# VISTA-VLM V8.0 Mask & Data Pipeline Integrity

**Generated:** `2026-12-30T08:29:48Z`

- **Critical V8.0 Fix:** `BaseAnomalyDataset.__getitem__()` in `vista_vlm/data/base.py` previously called `Image.open(sample.mask_path).convert("L")`, which could truncate `I;16`, palette `P`, and multi-channel `RGB`/`RGBA` masks **before** `canonicalize_binary_mask()` ran.
- Fixed to pass raw `m_im.copy()` directly inside a `with Image.open(...)` context manager (closing Windows handles safely).
- All positive integer instance IDs (including `>= 128`) are preserved as foreground.
- Ground-truth masks use **nearest-neighbor** resizing (`InterpolationMode.NEAREST`).
- Ambiguous non-integer float masks with max > 1.0 are rejected strictly.
- Verified by `tests/test_v7_4_mask_integrity.py` and `tests/test_v8_0_leakage_and_tracks.py::test_raw_pil_16bit_and_rgb_masks_preserved_in_base_dataset`.
