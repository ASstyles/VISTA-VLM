# VISTA-VLM V8.2 Leakage-Free Split Protocol

Canonical benchmark manifest: `data/manifests/real/visa_v8_2_canonical_benchmark.json`
- Source manifest SHA-256: `27f32afe598d48cbd67752becfb7aea424609a8fac7702c88773ee042040aad0`
- Locked split counts: `{'val_select': 280, 'val_tuning': 280, 'test': 480}`
- Locked test IDs SHA-256: `e1ad8a3c610d88d6066063f6e673aa94eabe98aed932556ce39230fb748b3f42`
- Disjointness enforced across `train`, `val_select`, `val_calibration`, `val_tuning`, and `test` via `SplitGuard`.
- Critical V8.1 fix: **all tracks** (`VISTA-Memory`, `VISTA-Full`, `PatchCore`, `PaDiM`, `VISTA-Edge`) are now evaluated on **identical locked test sample IDs**.
