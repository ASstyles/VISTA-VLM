# VISTA-VLM V7.2 — Training Convergence & Lifecycle Report

**Date:** 2026-12-29  
**Shared Trainer Module:** [`vista_vlm/training/trainer.py`](../vista_vlm/training/trainer.py) (`VISTATrainer`)  
**Raw History Artifact:** [`experiments/v7_2/training_history.json`](../experiments/v7_2/training_history.json)  
**Curves Directory:** `experiments/v7_2/curves/*.png`  
**Config SHA-256:** `configs/qualification_v7_2.yaml`

---

## 1. Root Cause Resolved

In V7.1, three scripts maintained independent duplicated training loops, and both `scripts/run_v7_qualification.py` (line 266) and `experiments/v7_1/multi_seed/run_multi_seed_validation.py` (line 116) hardcoded `for ep in range(1)` with no LR scheduler, gradient clipping, early stopping, validation monitoring, or best-checkpoint restoration.

In V7.2, **all** qualification, calibration, and multi-seed scripts delegate to `VISTATrainer`:
- Memory-first initialization (`fit_memory_bank` before optimization)
- Configurable optimizer (`adamw`, `adam`, `sgd`), LR scheduler (`cosine`, `step`, `plateau`, `none`), gradient clipping (`max_grad_norm=5.0`), optional CUDA AMP
- Deterministic seeding (`seed=42`) and resume-from-checkpoint support
- Strictly disjoint `val_selection` partition for early stopping and best-checkpoint selection (**never** the test partition)
- Per-epoch logging of loss components, validation loss, LR, gradient norms, epoch duration, and peak GPU memory
- Automatic anomaly diagnostics (overfitting, underfitting, gradient explosion, vanishing gradients, unstable loss)

---

## 2. Experimental Budget & Honest Hardware Note

- Recommended research budget in `configs/qualification_v7_2.yaml`: `10` epochs (up to `30` on GPU).
- Executed CPU qualification budget (`python scripts/run_v7_2_qualification.py --epochs 5`): `5` epochs per category with cosine LR (`1e-4 → 1.05e-5`), `early_stopping_patience=4`, `batch_size=4`, disjoint `val_selection` (`4–5` normal images per category, evaluated with deterministic synthetic perturbations).
- **Important Note:** Because `vista_vlm/models/backbones/dinov2.py` initializes with `pretrained=False` (stub), training optimizes only the fusion, decoder, and global head on top of randomly initialized frozen ViT-S/14 representations. Full 10–30 epoch convergence on real datasets with pretrained DINOv2 weights remains future GPU work.

---

## 3. Per-Category Training & Convergence Summary (5-Epoch Budget)

*Note: `epochs_analyzed` reflects epochs recorded inside the saved best checkpoint's `metadata.training_history` (snapshot up to `best_epoch`); all 6 categories ran the full 5 epochs.*

| Category | Best Ep | Start Train Loss | Best-Ep Train Loss | Relative Δ | Best Val Loss | Tail Stable? | Unstable / Grad Explosion / Vanishing | Diagnostics Flag |
|---|---:|---:|---:|---:|---:|:---:|:---:|---|
| `bottle` | **2** | 1.88974 | 1.84284 | −2.48% | 1.92026 | No (ep 1–2 saved) | None | Best checkpoint selected at ep 2 (ep 4–5 ticked up to `1.92085`) |
| `cable` | **5** | 1.92972 | 1.84658 | −4.31% | 1.95846 | **Yes** | None | `converged_evidence = True` |
| `capsule` | **5** | 1.89175 | 1.85052 | −2.18% | 1.92304 | **Yes** | None | `converged_evidence = True` |
| `leather` | **3** | 1.89108 | 1.87560 | −0.82% | 1.84736 | **Yes** | None | `POSSIBLE_UNDERFITTING` (small −0.82% loss change by ep 3) |
| `tile` | **3** | 1.89069 | 1.83740 | −2.82% | 1.84420 | **Yes** | None | `converged_evidence = True` |
| `candle` | **5** | 1.90106 | 1.82654 | −3.92% | 1.94433 | **Yes** | None | `converged_evidence = True` |

**Impact on Cable (Weakest V7.1 Category):**  
- V7.1 (1 epoch): Image AUROC = `0.7708`, IoU = `0.4851`  
- V7.2 (5 epochs, cosine LR, disjoint `val_selection`): Image AUROC = **`0.8281`** (**+0.0573**), IoU = **`0.5044`** (**+0.0193**)

---

## 4. Training Curves Generated

- `experiments/v7_2/curves/mvtec_bottle_curves.png`
- `experiments/v7_2/curves/mvtec_cable_curves.png`
- `experiments/v7_2/curves/mvtec_capsule_curves.png`
- `experiments/v7_2/curves/mvtec_leather_curves.png`
- `experiments/v7_2/curves/mvtec_tile_curves.png`
- `experiments/v7_2/curves/visa_candle_curves.png`

## 5. Reproduction Commands

```bash
# Train and evaluate full 6-category suite with shared VISTATrainer
python scripts/run_v7_2_qualification.py --config configs/qualification_v7_2.yaml --epochs 5

# Re-evaluate saved checkpoints without retraining
python scripts/evaluate_saved_v7_2.py
```
