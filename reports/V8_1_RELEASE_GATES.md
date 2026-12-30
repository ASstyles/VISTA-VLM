# VISTA-VLM V8.1 Release Gate Matrix

| Gate | Target | Status | Evidence |
|---|---|:---:|---|
| **Gate A — Engineering** | Ruff 0, pytest pass, Studio build, wheel/sdist | `PASS` | Verified locally (see `V8_1_FINAL_VERIFICATION.md`) |
| **Gate B — Dataset Validation** | Real verified datasets | `PARTIAL` | VisA (CC BY 4.0) mounted & verified; MVTec AD / BTAD / MPDD absent |
| **Gate C — Detection & Localization** | Img AUROC >= 0.98, Pix >= 0.99, AUPRO >= 0.95, IoU >= 0.60, Dice >= 0.75, FAR <= 5%, TinyR >= 80%, Tiny IoU >= 0.20 | `PARTIAL` | **PASSED:** AUPRO **`0.9536`** (>=0.95), FAR **`4.47%`** (<=5%). **Gaps remain:** Img AUROC `0.9623` (<0.98), Pix `0.9866` (<0.99), IoU `0.3569` (<0.60), Dice `0.5143` (<0.75), TinyR `52.81%` (<80%), Tiny IoU `0.0266` (<0.20). |
| **Gate D — Selective Reliability** | FP UB < 1% @ 95% conf (>=299 zero-fail defects/cat) | `FAIL` | ~60 defects/cat on VisA 5-partition test split; insufficient sample size |
| **Gate E — Performance** | Track A P95 < 100ms, Track B P95 < 150ms | `PARTIAL` | See `V8_1_INFERENCE_PERFORMANCE.md` (RTX 2050 4 GB CUDA) |
| **Gate F — Industrial Pilot** | Site shadow-mode validation | `BLOCKED` | Requires physical factory deployment |
| **Gate G — Safety Boundary** | Non-safety advisory only | `RESTRICTED_ADVISORY_ONLY` | No SIL/PL claimed |
| **Gate H — Reproducibility & Provenance** | Clean commit, hash-verified artifacts | `PROVISIONAL` | See `V8_1_RESEARCH_PROVENANCE.md` |
