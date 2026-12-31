# VISTA-VLM V8.2 Release Gate Matrix

| Gate | Target | Status | Notes |
|---|---|:---:|---|
| 1. Engineering | Pytest pass, Studio build, notebooks AST | `PASS` | Verified locally |
| 2. Dataset Validation | Real verified datasets | `PARTIAL` | VisA verified (CC BY 4.0); MVTec/BTAD/MPDD `BLOCKED` |
| 3. Detection | Img AUROC >= 0.98 | `PARTIAL` | Evaluated on canonical 480-sample set (see `V8_2_MULTI_CATEGORY_RESULTS.md`) |
| 4. Localization | Pix >= 0.99, AUPRO >= 0.96, IoU >= 0.60, Dice >= 0.75, Tiny IoU >= 0.20 | `PARTIAL` | Measured improvement via Guided Filter + Stride-7 + ROI 2.0; targets not yet fully met |
| 5. Reliability | FP UB < 1% @ 95% conf (>=299 zero-fail/cat) | `FAIL` | `INSUFFICIENT_DATA` (20–60 defects/cat) |
| 6. Performance | Track A P95 < 100ms, Track B P95 < 150ms | `PARTIAL` | See `V8_2_PERFORMANCE.md` (`VISTA-Edge` far exceeds FPS target) |
| 7. Industrial Pilot | Physical factory shadow-mode | `BLOCKED` | Requires factory line access |
| 8. Reproducibility | Hash-verified JSON & scripts | `PROVISIONAL` | Historical VisA exposure disclosed; live commit recorded |
