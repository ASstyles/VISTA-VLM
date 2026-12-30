# VISTA-VLM V8.0 Selective Reliability & Clopper-Pearson Risk Bounds

**Generated:** `2026-12-30T08:29:48Z`

Target: `<1%` false-pass risk at `95%` one-sided Clopper-Pearson confidence (`>=299` independent zero-failure accepted defective samples required per category).

| Category | Strict UB Status | Test Coverage | FP / Def Acc | Obs FP Rate | Exact 95% UB | Guarantee Status |
|---|---|---:|---:|---:|---:|---|
| `visa/candle` | `NO_VALID_OPERATING_POINT` | 0.00% | 0/0 | N/A | 100.00% | `NO_VALID_OPERATING_POINT_ALL_ROUTED_TO_HUMAN_REVIEW` |
| `visa/capsules` | `NO_VALID_OPERATING_POINT` | 0.00% | 0/0 | N/A | 100.00% | `NO_VALID_OPERATING_POINT_ALL_ROUTED_TO_HUMAN_REVIEW` |
| `visa/cashew` | `NO_VALID_OPERATING_POINT` | 0.00% | 0/0 | N/A | 100.00% | `NO_VALID_OPERATING_POINT_ALL_ROUTED_TO_HUMAN_REVIEW` |
| `visa/chewinggum` | `NO_VALID_OPERATING_POINT` | 0.00% | 0/0 | N/A | 100.00% | `NO_VALID_OPERATING_POINT_ALL_ROUTED_TO_HUMAN_REVIEW` |
| `visa/fryum` | `NO_VALID_OPERATING_POINT` | 0.00% | 0/0 | N/A | 100.00% | `NO_VALID_OPERATING_POINT_ALL_ROUTED_TO_HUMAN_REVIEW` |
| `visa/macaroni1` | `NO_VALID_OPERATING_POINT` | 0.00% | 0/0 | N/A | 100.00% | `NO_VALID_OPERATING_POINT_ALL_ROUTED_TO_HUMAN_REVIEW` |
| `visa/macaroni2` | `NO_VALID_OPERATING_POINT` | 0.00% | 0/0 | N/A | 100.00% | `NO_VALID_OPERATING_POINT_ALL_ROUTED_TO_HUMAN_REVIEW` |
| `visa/pcb1` | `NO_VALID_OPERATING_POINT` | 0.00% | 0/0 | N/A | 100.00% | `NO_VALID_OPERATING_POINT_ALL_ROUTED_TO_HUMAN_REVIEW` |
| `visa/pcb2` | `NO_VALID_OPERATING_POINT` | 0.00% | 0/0 | N/A | 100.00% | `NO_VALID_OPERATING_POINT_ALL_ROUTED_TO_HUMAN_REVIEW` |
| `visa/pcb3` | `NO_VALID_OPERATING_POINT` | 0.00% | 0/0 | N/A | 100.00% | `NO_VALID_OPERATING_POINT_ALL_ROUTED_TO_HUMAN_REVIEW` |
| `visa/pcb4` | `NO_VALID_OPERATING_POINT` | 0.00% | 0/0 | N/A | 100.00% | `NO_VALID_OPERATING_POINT_ALL_ROUTED_TO_HUMAN_REVIEW` |
| `visa/pipe_fryum` | `NO_VALID_OPERATING_POINT` | 100.00% | 5/60 | 8.33% | 16.73% | `SAMPLE_SIZE_LIMITED_ESTIMATE` |

When strict bounds cannot be established, VISTA-VLM defaults fail-closed to `HUMAN_REVIEW`.
