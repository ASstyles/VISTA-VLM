# VISTA-VLM V7.2 — Real-Data Qualification & Provenance Audit

**Audit Date:** 2026-12-29  
**Gate B Status:** `BLOCKED`  
**Commercial Use Warning:** Public industrial anomaly datasets listed below are **Non-Commercial / Research Use Only**. Downloading a dataset does NOT grant commercial deployment rights.

---

## 1. Local Dataset Presence Audit (`scripts/acquire_datasets.py --audit`)

| Dataset | Expected Path | Version | Mounted? | Categories Verified | Images / Masks | License | Commercial Use | Status |
|---|---|---|:---:|:---:|:---:|---|:---:|:---:|
| **MVTec AD** | `data/real/mvtec_ad` (alias: `data/real/mvtec`) | 1.0 (official release) | No (`.gitkeep` only) | 0 / 15 | 0 / 0 | CC BY-NC-SA 4.0 | **No** | `ABSENT_OR_INCOMPLETE` |
| **VisA** | `data/real/visa` | 2022-09-22 | No (`.gitkeep` only) | 0 / 11 | 0 / 0 | Custom Amazon License (Research Use Only) | **No** | `ABSENT_OR_INCOMPLETE` |
| **BTAD** | `data/real/btad` | 1.0 | No (`.gitkeep` only) | 0 / 3 | 0 / 0 | Research Use Only | **No** | `ABSENT_OR_INCOMPLETE` |
| **MPDD** | `data/real/mpdd` | 1.0 | No (`.gitkeep` only) | 0 / 6 | 0 / 0 | CC BY-NC 4.0 | **No** | `ABSENT_OR_INCOMPLETE` |

**Blocker Details:**  
No genuine external industrial dataset archives or extracted images are mounted on this host. Per VISTA-VLM V7.2 non-negotiable rules:
- No data acquisition was fabricated.
- No fake real-data manifests were created.
- `is_real` remains `false` for all synthetic benchmark runs.
- Gate B remains **`BLOCKED`** until genuine official archives are downloaded, SHA-256 verified, extracted into `data/real/<dataset>/`, and evaluated.

---

## 2. Remedies Applied to Dataset Infrastructure in V7.2

1. **Path Alias Resolution:** Fixed mismatch between repository folder `data/real/mvtec_ad/` and code expecting `data/real/mvtec/` in both `scripts/acquire_datasets.py` and `vista_vlm/data/manifest_manager.py`.
2. **Accurate Category Counts:** Fixed `verify_dataset_presence()` reporting `0/0` when a mount path was missing; now accurately reports `0/15` (MVTec), `0/11` (VisA), `0/3` (BTAD), `0/6` (MPDD) plus separate image and mask counts, source URLs, versions, and commercial-use flags.
3. **Official vs Research Partition Separation (`vista_vlm/data/mvtec.py`):**
   - `protocol="official"`: Preserves 100% of `train/good` and 100% of `test/*` untouched.
   - `protocol="4partition"`: `train`, `val_calibration`, `val_tuning`, `test`.
   - `protocol="5partition"`: Adds disjoint `val_selection` for early stopping / checkpoint selection.
   - `protocol="6partition"`: Adds disjoint `val_risk_audit` for independent selective-policy risk auditing.
4. **Strict VisA Official CSV Validation (`vista_vlm/data/visa.py`):**
   - Rejects empty image paths, missing image files, missing mask files, duplicate paths across splits, invalid split enum values, invalid label enum values, and anomalous samples placed in `train`.
   - Records exact split protocol tag (`official_visa_split_csv` vs `deterministic_folder_partition`).

---

## 3. Strict Separation of Benchmark Result Groups

VISTA-VLM V7.2 enforces separate reporting tracks that are **never mixed into a single metric**:

| Group | Description | Current V7.2 Status |
|---|---|---|
| **1. Synthetic Regression Testing** | Procedural synthetic fixtures (`data/synthetic_fixtures/`, `is_real=false`) | Active (`6 categories`) |
| **2. Official-Protocol Real-Data Evaluation** | Untouched official train/test splits on MVTec AD / VisA (`is_real=true`) | `BLOCKED` (awaiting data) |
| **3. Custom Multi-Partition Research Evaluation** | 4/5/6-partition zero-leakage evaluation on real datasets | `BLOCKED` (awaiting data) |
| **4. Cross-Dataset Generalization** | MVTec → VisA / BTAD transfer | `BLOCKED` (awaiting data) |
| **5. Industrial Pilot Evaluation** | Partner facility physical camera + PLC shadow mode | `BLOCKED` (Gate F) |

---

## 4. Reproducible Acquisition Commands (When Authorized on Networked Host)

```bash
# Audit current status and licenses
python scripts/acquire_datasets.py --audit
python scripts/acquire_datasets.py --info all

# Download and SHA-256 verify official archives (review license terms first)
python scripts/acquire_datasets.py --download mvtec
python scripts/acquire_datasets.py --download visa
python scripts/acquire_datasets.py --download btad
python scripts/acquire_datasets.py --download mpdd

# Re-audit after extraction
python scripts/acquire_datasets.py --audit
```
