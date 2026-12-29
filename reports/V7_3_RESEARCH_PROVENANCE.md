# VISTA-VLM V7.3 — Research Provenance & Reproducibility Report

**Date:** 2026-12-29  
**Implementation:** `vista_vlm/utils/provenance.py`  
**Regression Tests:** `tests/test_v7_3_provenance.py` (`3 passed`)

---

## 1. Root Cause of the V7.2 Provenance Defect

`reports/v7_qualification/v7_2_qualification_report.json` recorded:
```json
"source_commit": "d8599f9556350c53107ba9e31b6d24ec68a7c169"
```
That SHA identifies **V7.1.0**, not the V7.2 evaluation implementation.

**Root cause:** `scripts/run_v7_2_qualification.py` invoked `git rev-parse HEAD` **before** the V7.2 edits were committed to the branch (while `HEAD` still pointed to `d8599f9`). Because it neither checked `git status --porcelain` nor separated `model_source_commit`, `evaluation_code_commit`, `backbone_*`, and `dataset_manifest_sha256`, the artifact falsely appeared to be produced by clean V7.1 code.

---

## 2. V7.3 Immutable Provenance Schema

Every V7.3 experiment and qualification artifact generated via `build_provenance_metadata()` records all 24 mandatory fields:

| Field | Purpose |
|---|---|
| `experiment_id` | Immutable identifier (`<prefix>_<UTC>_s<seed>_<sha8>`) |
| `vista_version` | Package version (`7.3.0`) |
| `evaluation_code_commit` | Git SHA of the evaluation harness |
| `model_source_commit` | Git SHA of the model implementation |
| `model_checkpoint_sha256` | Full 64-char SHA-256 of the saved model `.pth` |
| `backbone_model_id` | Official upstream HF ID (`facebook/dinov2-small`) |
| `backbone_revision` | Pinned upstream commit (`ed25f3a31f01632728cabb09d1542f84ab7b0056`) |
| `backbone_checkpoint_sha256` | Verified SHA-256 of `model.safetensors` (`ae1e99fc...`) |
| `backbone_weights_status` | `pretrained_verified` or `uninitialized_random_test_only` |
| `dataset_provenance` | `real_public_dataset` vs `procedural_synthetic_benchmark_fixture` |
| `dataset_manifest_sha256` | SHA-256 of acquisition or fixture manifest |
| `config_sha256` | SHA-256 of exact YAML configuration |
| `calibration_sha256` | SHA-256 of saved conformal calibration JSON |
| `seed` | Deterministic RNG seed |
| `epochs_budget` / `epochs_completed` | Planned vs actually executed training epochs |
| `device` / `hardware_summary` | Exact CPU/CUDA execution device & host summary |
| `python_version` / `torch_version` | Runtime versions |
| `timestamp` | ISO-8601 UTC execution timestamp |
| `git_dirty` | `true` if tracked files had uncommitted modifications |
| `is_provisional` | `true` whenever `git_dirty=true` |
| `reproduce_command` | Exact CLI command to reproduce the run |

---

## 3. Fail-Closed Validation Rules

`validate_provenance_record()` rejects:
1. Missing or empty values for any of the 24 required fields (`MISSING_FIELD`).
2. Dirty working tree when `require_clean_git=True` (`DIRTY_WORKING_TREE`).
3. Non-pretrained backbones (`uninitialized_random_test_only`) when `require_pretrained=True` (`INVALID_BACKBONE_STATUS`).
4. Missing or malformed 64-hex SHA-256 checkpoint hash when `require_checkpoint_hash=True` (`INVALID_CHECKPOINT_HASH`).
5. On-disk hash mismatches for any referenced file (`HASH_MISMATCH` / `MISSING_ARTIFACT`).

`build_provenance_metadata(..., allow_dirty=False)` refuses outright to emit a final non-provisional manifest from an uncommitted working tree.

---

## 4. Historical Artifact Preservation

Historical artifacts are preserved untouched and explicitly distinguished from V7.3:
- **V7.0 (`aa36918`)**: Uninitialized random frozen ViT stub, train-before-memory-bank, synthetic fixtures.
- **V7.1 (`d8599f9`)**: Uninitialized random frozen ViT stub, memory-first unified scoring, synthetic fixtures.
- **V7.2 (`4db70af`, PR #5 merged)**: Uninitialized random frozen ViT stub, multi-epoch trainer, SDPA attention, synthetic fixtures (note: `v7_2_qualification_report.json` was generated from dirty tree on top of `d8599f9`).
- **V7.3 (this branch)**: Authentic verified pretrained `facebook/dinov2-small` (`pretrained_verified`), separated provenance fields, and real VisA dataset acquisition when mounted.
