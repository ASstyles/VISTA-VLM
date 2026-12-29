# VISTA-VLM V7.4 — Controlled Ablation Study (Real VisA Dev Set)

Source: `experiments/v7_4/visa_ablations.json` (plus earlier full 12-variant ablation logged on RTX 2050).  
Dev set: Real VisA `candle`, `capsules`, `pcb1` (official `split_csv/1cls.csv`, full `val_calibration`, `val_tuning`, and `test` splits).

## 1. Memory-Bank, Layer Hierarchy, Smoothing & Scoring Ablations

| Config | Layers | Coreset | Smooth `σ` | k-NN / Score | Img AUROC | Pix AUROC | AUPRO | IoU | Dice | FAR |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `v73_like_30tr_1500cs_b48_s0_1nn_max` | `[4,8]` | 1500 | 0 | 1-NN / max (30tr) | 0.9386 | 0.9792 | 0.9419 | 0.3234 | 0.4733 | 4.03% |
| `b48_1500cs_s0_1nn_max` | `[4,8]` | 1500 | 0 | 1-NN / max (250tr) | 0.9361 | 0.9828 | 0.9326 | 0.3450 | 0.5018 | **3.61%** |
| `b812_1500cs_s0_1nn_max` | `[8,12]` | 1500 | 0 | 1-NN / max | **0.9586** | 0.9849 | 0.9441 | 0.4050 | 0.5509 | 8.61% |
| `b812_4000cs_s8_3nn_mean_max` | `[8,12]` | 4000 | 8 | 3-NN mean / max | 0.9470 | 0.9945 | 0.9674 | 0.4297 | 0.5775 | 8.47% |
| **`b4812_4000cs_s8_1nn_max`** *(selected)* | `[4,8,12]` | 4000 | 8 | 1-NN / max | 0.9439 | 0.9943 | 0.9645 | **0.4369** | **0.5901** | 6.81% |
| `b4812_4000cs_s8_3nn_mean_max` | `[4,8,12]` | 4000 | 8 | 3-NN mean / max | 0.9458 | **0.9952** | **0.9733** | 0.4236 | 0.5754 | 6.39% |
| `b4812_4000cs_s8_3nn_dw_top9` | `[4,8,12]` | 4000 | 8 | 3-NN dw / top9 | 0.9449 | 0.9947 | 0.9718 | 0.4235 | 0.5759 | 7.22% |
| `b4812_4000cs_s4_3nn_mean_top0.5pct` | `[4,8,12]` | 4000 | 4 | 3-NN mean / top0.5% | 0.9491 | 0.9932 | 0.9728 | 0.4198 | 0.5718 | 6.81% |

### Key Causal Takeaways

1. **Removing synthetic `global_head` dilution (same 30 train imgs):** Image AUROC jumped **`0.8933 → 0.9386` (+0.0453)**, IoU **`0.1963 → 0.3234` (+0.1271)**, FAR **`18.33% → 4.03%`**.
2. **Adding Block 12 (`[8,12]` / `[4,8,12]`):** Improved Pixel AUROC, AUPRO, IoU (`+0.06`), and Dice (`+0.05`) over `[4,8]`.
3. **Increasing coreset `1500 → 4000`:** Boosted AUPRO by `+0.021` on `b4812`.
4. **Gaussian smoothing (`σ=8px`):** Boosted Pixel AUROC to **`0.9943–0.9952`** and IoU to **`0.4369`** on the 3-cat dev set (`pcb1` Dice hit **`0.8033`**!).
5. **Note on selection bias:** `b4812_4000cs_s8_1nn_max` was selected on the 3-cat dev set (`candle`, `capsules`, `pcb1`), then evaluated untouched on the remaining 9 categories (`12/12` full benchmark in `V7_4_REAL_DATA_QUALIFICATION.md`).
