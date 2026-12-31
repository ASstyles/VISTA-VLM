# VISTA-VLM V8.2 Adaptive ROI 2.0 Results

Improvements over V8.1: batched GPU ROI pass, duplicate-ROI IoU suppression (`0.30`), uncertainty-guided borderline crop expansion (`1.15×`), median baseline alignment between global & zoomed crops, and early exit.

Trigger stats per category:
```json
{
  "candle": {
    "n_test": 40,
    "triggered": 19,
    "rate": 0.475,
    "trigger_thr": 1.2827
  },
  "capsules": {
    "n_test": 40,
    "triggered": 23,
    "rate": 0.575,
    "trigger_thr": 1.4038
  },
  "cashew": {
    "n_test": 40,
    "triggered": 23,
    "rate": 0.575,
    "trigger_thr": 1.3205
  },
  "chewinggum": {
    "n_test": 40,
    "triggered": 21,
    "rate": 0.525,
    "trigger_thr": 1.3565
  },
  "fryum": {
    "n_test": 40,
    "triggered": 23,
    "rate": 0.575,
    "trigger_thr": 1.2826
  },
  "macaroni1": {
    "n_test": 40,
    "triggered": 11,
    "rate": 0.275,
    "trigger_thr": 1.2976
  },
  "macaroni2": {
    "n_test": 40,
    "triggered": 23,
    "rate": 0.575,
    "trigger_thr": 1.3578
  },
  "pcb1": {
    "n_test": 40,
    "triggered": 19,
    "rate": 0.475,
    "trigger_thr": 1.4018
  },
  "pcb2": {
    "n_test": 40,
    "triggered": 21,
    "rate": 0.525,
    "trigger_thr": 1.4069
  },
  "pcb3": {
    "n_test": 40,
    "triggered": 19,
    "rate": 0.475,
    "trigger_thr": 1.3963
  },
  "pcb4": {
    "n_test": 40,
    "triggered": 26,
    "rate": 0.65,
    "trigger_thr": 1.3729
  },
  "pipe_fryum": {
    "n_test": 40,
    "triggered": 25,
    "rate": 0.625,
    "trigger_thr": 1.2606
  }
}
```
