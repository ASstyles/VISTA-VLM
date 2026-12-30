# VISTA-VLM V8.1 External Dataset Validation Status

| External Dataset | Status | Blocker / Next Step |
|---|---|---|
| **MVTec AD** | `BLOCKED` (unavailable locally) | Requires free non-commercial registration at mvtec.com (CC BY-NC-SA 4.0) |
| **BTAD** | `BLOCKED` (unavailable locally) | Legacy host `dm.infor.uva.es` unreachable; download via official mirror under research license |
| **MPDD** | `BLOCKED` (unavailable locally) | Download manually from github.com/stepanje/MPDD (CC BY-NC 4.0) |

All dataset loaders (`MVTecDataset`, `BTADDataset`, `MPDDDataset`) and `SplitGuard` checks are implemented and unit-tested. No external blind benchmark metrics are claimed or fabricated.
