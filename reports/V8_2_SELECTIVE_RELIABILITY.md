# VISTA-VLM V8.2 Selective Reliability & Clopper-Pearson Risk Bounds

- **Target:** False-pass upper bound `<1%` at `95%` one-sided confidence (requires `>=299` independent zero-failure defective observations per category).
- **Current Status:** `INSUFFICIENT_DATA` (`20` defective images/cat in canonical test set; `60` in full VisA test split).
- Permitted dispositions: `ACCEPT`, `REJECT`, `HOLD`, `QUARANTINE`, `HUMAN_REVIEW`.
