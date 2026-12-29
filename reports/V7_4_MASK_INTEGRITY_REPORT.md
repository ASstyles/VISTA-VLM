# VISTA-VLM V7.4 — Mask Integrity & Preprocessing Report

## 1. Root Cause Remediated

Previous V7.3 mask handling in `vista_vlm/data/transforms.py` used `if 0 < int(m_np.max()) < 128:` only for PIL images, leaving edge cases vulnerable:
- Instance-ID masks containing IDs `>= 128` (e.g., dense disconnected defects) could pass through un-binarized.
- 16-bit integer masks (`uint16` / `I;16`) and `int32` PyTorch tensors had inconsistent scaling paths.
- Arbitrary fractional float masks with values `> 1.0` lacked explicit rejection.

## 2. V7.4 Canonical Conversion Pipeline (`canonicalize_binary_mask`)

Every supported mask type is converted to canonical `{0, 255}` uint8 PIL `'L'` **strictly BEFORE** `TF.resize(..., interpolation=NEAREST)`:
- **PIL:** `L`, `1`, `P`, `I`, `I;16`, `RGB`, `RGBA`.
- **NumPy:** `bool`, `uint8`, `uint16`, `int32`, `int64`, `float32`, `float64`.
- **PyTorch tensors:** integer, bool, or float tensors.
- **Rules:**
  - `bool` and integer masks (`0/1`, `0/255`, or arbitrary instance IDs `{0, 1, 2, ..., N}` including `>= 128`): EVERY positive value (`> 0`) maps to foreground `255`.
  - All-zero normal masks remain identically `0.0`.
  - Floating-point masks strictly in `[0, 1]` apply explicit `float_threshold` (default `0.2`).
  - Integer-valued float masks `> 1.0` map `> 0` to `255`.
  - Ambiguous fractional float masks `> 1.0` raise `ValueError` when `strict_multiclass_float=True`.
  - Non-finite (`NaN`/`Inf`) or negative values raise `ValueError`.
- Single-pixel defects and 1-pixel thin lines are preserved under nearest-neighbor resize.

## 3. Regression Verification

Verified by `tests/test_v7_4_mask_integrity.py` (`5/5` tests passing):
- `test_pil_instance_id_masks_including_high_ids`
- `test_numpy_and_tensor_mask_formats`
- `test_all_zero_and_single_pixel_and_thin_line`
- `test_ambiguous_fractional_float_mask_rejected`
- `test_16bit_pil_mask_preserved`
