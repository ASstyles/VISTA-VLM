# VISTA-VLM V7.4 — Real-Data Qualification Report (All 12 VisA Categories)

**Authoritative raw artifact:** `reports/v7_4_qualification/v7_4_real_visa_full12_s42.json`  
**Experiment ID:** `v7_4_real_visa_full12_20261229T165807Z_s42_6a55c2db`  
**Dataset:** Official Amazon Science VisA `2022-09-22` (`is_real=true`, `CC BY 4.0`, archive SHA-256 `2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362`)  
**Split protocol:** Official `split_csv/1cls.csv` (strictly disjoint `train` / `val_calibration` / `val_tuning` / `test`)  
**Backbone:** Verified pretrained `facebook/dinov2-small` (`rev=ed25f3a31f`, `weights_status=pretrained_verified`)  
**Hardware:** `NVIDIA GeForce RTX 2050` (4 GB VRAM, `torch 2.6.0+cu124`, Python `3.12.16`)  
**Total untouched test images evaluated:** `1,730` across **`12/12`** categories (`runtime=4567.7s`).  
**Selected config:** `b4812_4000cs_s8_1nn_max` (`layers=[4,8,12]`, L2-normalized, `coreset=4000`, `1-NN`, Gaussian `σ=8px`, `max` image score).

## 1. Macro Summary Across All 12 Real VisA Categories

| Model (Verified Pretrained DINOv2) | Macro Image AUROC | Macro Pixel AUROC | Macro AUPRO | Macro IoU | Macro Dice | Macro FAR |
|---|---:|---:|---:|---:|---:|---:|
| **PaDiM** (`[4]`, `d=100`) | 0.7299 ± 0.1112 | 0.9351 | 0.7085 | 0.0871 | 0.1493 | 62.31% |
| **PatchCore** (`[4,8]`, `1500cs`, `1-NN`) | **0.9426** ± 0.0319 | 0.9575 | 0.8761 | 0.2362 | 0.3664 | **2.87%** |
| **VISTA-VLM V7.4** (`[4,8,12]`, `4000cs`, `σ=8`) | 0.9409 ± 0.0480 | **0.9824** | **0.9085** | **0.2741** | **0.4017** | 4.81% |

- **V7.3 pilot (3 cats, 30tr, hybrid)** → **V7.4 (12 cats, 250tr, `b4812_4000cs_s8`)**: Image AUROC `0.8933 → 0.9409`, Pixel AUROC `0.9803 → 0.9824`, IoU `0.1963 → 0.2741`, Dice `0.3249 → 0.4017`, FAR `18.33% → 4.81%` (**CLEARS `<= 5%` target!**).
- **Sample-weighted metrics (`N=1,730`):** Img AUROC `0.9380`, Pix AUROC `0.9835`, AUPRO `0.9105`, IoU `0.2719`, Dice `0.3979`, FAR `4.87%`.
- **Pooled cross-category diagnostic ONLY** (NOT macro): VISTA `0.9222` (AP `0.9398`) vs PatchCore `0.9053` vs PaDiM `0.6893`.

## 2. Hierarchical Category-Stratified Bootstrap (1,000 Resamples, `is_provisional=false`)

| Model | Macro Image AUROC (95% CI) | Macro Image AP (95% CI) |
|---|---|---|
| **VISTA-VLM V7.4** | `0.9409` (`[0.9081, 0.9654]`) | `0.9437` (`[0.9051, 0.9729]`) |
| **PatchCore** | `0.9426` (`[0.9196, 0.9612]`) | `0.9477` (`[0.9208, 0.9694]`) |
| **PaDiM** | `0.7299` (`[0.6622, 0.7968]`) | `0.7622` (`[0.6940, 0.8356]`) |

## 3. Paired Statistical Comparisons (12/12 Categories)

- **VISTA V7.4 vs PaDiM:** `12W / 0T / 0L`, Macro Δ Img AUROC **`+0.2109`** (CI `[+0.1533, +0.2723]`, Wilcoxon **`p = 0.000488`**), Δ Pix AUROC **`+0.0473`**, Δ IoU **`+0.1870`**.
- **VISTA V7.4 vs PatchCore:** `8W / 0T / 4L`, Macro Δ Img AUROC `-0.0018` (CI `[-0.0233, +0.0179]`, Wilcoxon `p = 0.6772`), **Δ Pix AUROC `+0.0249`**, **Δ IoU `+0.0379`**, **Δ AUPRO `+0.0324`**.

## 4. Per-Category Results (All 12 Real VisA Categories)

| Category | Train (used/avail) | Cal | Tune | Test | VISTA Img | VISTA Pix | VISTA AUPRO | VISTA IoU | VISTA Dice | VISTA FAR | PC Img | PD Img | Policy Status | Cov | FP/Acc | UB95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `visa/candle` | 250/720 | 180 | 40 | 160 | 0.9414 | 0.9950 | 0.9709 | 0.2868 | 0.4458 | 8.75% | 0.9200 | 0.8164 | `NO_VALID_OPERATING_POINT` | 0.00% | 0/0 | 100.00% |
| `visa/capsules` | 250/434 | 108 | 32 | 128 | 0.9641 | 0.9912 | 0.9667 | 0.3525 | 0.5213 | 4.17% | 0.9630 | 0.6180 | `NO_VALID_OPERATING_POINT` | 0.00% | 0/0 | 100.00% |
| `visa/cashew` | 250/360 | 90 | 30 | 120 | 0.9503 | 0.9441 | 0.7800 | 0.3730 | 0.5434 | 0.00% | 0.8906 | 0.6937 | `NO_VALID_OPERATING_POINT` | 0.00% | 0/0 | 100.00% |
| `visa/chewinggum` | 250/363 | 90 | 30 | 120 | 0.9703 | 0.9865 | 0.8313 | 0.4464 | 0.6173 | 7.50% | 0.9613 | 0.9503 | `VALID_EMPIRICAL_UNBOUNDED` | 100.00% | 8/80 | 17.32% |
| `visa/fryum` | 250/360 | 90 | 30 | 120 | 0.9556 | 0.9508 | 0.9212 | 0.0634 | 0.1192 | 10.00% | 0.9647 | 0.7887 | `VALID_EMPIRICAL_UNBOUNDED` | 100.00% | 21/80 | 35.56% |
| `visa/macaroni1` | 250/720 | 180 | 40 | 160 | 0.8973 | 0.9806 | 0.8492 | 0.0603 | 0.1138 | 1.25% | 0.9430 | 0.6905 | `NO_VALID_OPERATING_POINT` | 0.00% | 0/0 | 100.00% |
| `visa/macaroni2` | 250/720 | 180 | 40 | 160 | 0.8200 | 0.9920 | 0.9293 | 0.0658 | 0.1236 | 1.25% | 0.8916 | 0.6294 | `NO_VALID_OPERATING_POINT` | 0.00% | 0/0 | 100.00% |
| `visa/pcb1` | 250/724 | 180 | 40 | 160 | 0.9263 | 0.9966 | 0.9559 | **0.6713** | **0.8033** | 7.50% | 0.9253 | 0.6822 | `NO_VALID_OPERATING_POINT` | 0.00% | 0/0 | 100.00% |
| `visa/pcb2` | 250/721 | 180 | 40 | 160 | 0.9200 | 0.9863 | 0.9072 | 0.2474 | 0.3966 | 5.00% | 0.9272 | 0.6173 | `NO_VALID_OPERATING_POINT` | 0.00% | 0/0 | 100.00% |
| `visa/pcb3` | 250/724 | 181 | 40 | 161 | 0.9614 | 0.9852 | 0.9020 | 0.1239 | 0.2205 | 3.70% | 0.9534 | 0.5844 | `VALID_EMPIRICAL_UNBOUNDED` | 100.00% | 22/80 | 36.89% |
| `visa/pcb4` | 250/724 | 180 | 40 | 161 | **0.9877** | 0.9874 | 0.9184 | 0.3533 | 0.5221 | 8.64% | 0.9782 | 0.8747 | `NO_VALID_OPERATING_POINT` | 0.00% | 0/0 | 100.00% |
| `visa/pipe_fryum` | 250/360 | 90 | 30 | 120 | **0.9959** | **0.9928** | **0.9704** | 0.2449 | 0.3934 | **0.00%** | 0.9934 | 0.8134 | `NO_VALID_OPERATING_POINT` | 0.00% | 0/0 | 100.00% |

## 5. Multi-Seed Stability (`[42, 43, 44, 45, 46]`, All 12 Categories)

Source: `experiments/v7_4/visa_multiseed.json`

| Metric | Mean ± Std (5 Seeds) | Range |
|---|---:|---|
| Image AUROC | **`0.9407 ± 0.0020`** | `[0.9384, 0.9435]` |
| Pixel AUROC | **`0.9830 ± 0.0002`** | `[0.9828, 0.9833]` |
| AUPRO | **`0.9082 ± 0.0015`** | `[0.9065, 0.9105]` |
| IoU | **`0.2682 ± 0.0049`** | `[0.2643, 0.2741]` |
| Dice | **`0.3940 ± 0.0063`** | `[0.3883, 0.4017]` |
| FAR | **`4.94% ± 0.27%`** | `[4.60%, 5.33%]` |

_Gate C remains `FAIL` because Image AUROC (`0.9409 < 0.98`), Pixel AUROC (`0.9824 < 0.99`), AUPRO (`0.9085 < 0.92`), IoU (`0.2741 < 0.68`), and Dice (`0.4017 < 0.80`) remain below frozen targets (only FAR `4.81% <= 5%` passed macro)._
