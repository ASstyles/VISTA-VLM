# VISTA-VLM V7.4 — Multimodal Vision-Language Verification Report

## 1. Authentic Pretrained CLIP Integration

V7.3's randomly initialized custom vision/text encoders and ASCII `SimpleCLIPTokenizer` have been replaced with official Hugging Face **`openai/clip-vit-base-patch16`** (`vista_vlm/models/backbones/clip_vision.py`, `vista_vlm/models/language_verifier.py`).

| Field | Value |
|---|---|
| Model ID | `openai/clip-vit-base-patch16` |
| Upstream Class | `transformers.CLIPModel` + `transformers.CLIPProcessor` |
| Tokenizer | Official `CLIPTokenizer` |
| Pinned Revision | `57c216476eefef5ab752ec549e440a49ae4ae5f3` |
| Weights File | `pytorch_model.bin` (SHA-256 verified BEFORE load; upstream repo lacks safetensors) |
| SHA-256 | `ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0` |
| SHA-256 Verified | `True` |
| Weights Status | `pretrained_verified` |
| Projection Dim | `512` |
| Loading Errors | `missing_keys=[]`, `unexpected_keys=[]`, `mismatched_keys=[]`, `error_msgs=[]` (`398/398` tensors loaded) |
| Runtime Design | Lazy loading, independently configurable, `trust_remote_code=False`, offline cache supported |

> [!NOTE]
> All reported CLIP scores are **raw cosine similarities in `[-1, 1]`**, **NOT** calibrated probabilities.

## 2. Real VisA Multimodal Evaluation (360 Real Images, All 12 Categories)

Source: `experiments/v7_4/clip_multimodal_eval.json` (15 normal + 15 anomalous untouched test images per category, CPU execution, `runtime=150.37s`).

| Metric | Measured Value |
|---|---:|
| Total real images evaluated | `360` (12 categories × 30) |
| Macro Zero-Shot Defect AUROC (Template A) | **`0.7078`** |
| Macro Zero-Shot Defect AUROC (Template B) | **`0.5167`** |
| Zero-Shot 12-Category Recognition Accuracy | **`49.72%`** (random chance: `8.33%`) |
| Prompt Sensitivity (mean `|Δ|`) | `0.0120` |
| Inference Latency (CPU, per image) | P50 **`285.08 ms`**, P95 **`556.41 ms`** |

### Per-Category Breakdown

| Category | Defect AUROC (Template A) | Defect AUROC (Template B) | Category Rec. Acc | Mean Normal Margin | Mean Anomaly Margin |
|---|---:|---:|---:|---:|---:|
| `candle` | **0.9733** | 0.3556 | 100.0% | -0.0045 | +0.0045 |
| `capsules` | 0.7556 | 0.4711 | 100.0% | -0.0435 | -0.0393 |
| `cashew` | **0.8844** | 0.1022 | 100.0% | +0.0017 | +0.0126 |
| `chewinggum` | **0.8311** | 0.6444 | 100.0% | -0.0079 | +0.0060 |
| `fryum` | **0.8222** | 0.5644 | 0.0% | +0.0218 | +0.0279 |
| `macaroni1` | 0.7600 | 0.7778 | 100.0% | -0.0023 | +0.0024 |
| `macaroni2` | 0.7022 | 0.5067 | 0.0% | +0.0033 | +0.0079 |
| `pcb1` | 0.3022 | 0.1333 | 0.0% | +0.0014 | -0.0026 |
| `pcb2` | 0.5111 | 0.6400 | 0.0% | -0.0021 | -0.0021 |
| `pcb3` | 0.5689 | 0.6000 | 0.0% | -0.0113 | -0.0095 |
| `pcb4` | 0.7600 | 0.6756 | 96.7% | -0.0111 | -0.0068 |
| `pipe_fryum` | 0.6222 | 0.7289 | 0.0% | -0.0005 | +0.0031 |

## 3. Honest Scientific Conclusions

1. **Pretrained CLIP delivers genuine semantic signal** on macroscopic objects (`candle`: `0.9733`, `cashew`: `0.8844`, `chewinggum`: `0.8311`, `fryum`: `0.8222`) and unseen-prompt sanity checks (`normal_scene` `0.2154` / `surface_crack` `0.2079` vs `unrelated_animal` `0.0874`).
2. **Severe prompt sensitivity:** Simply changing phrasing from Template A to Template B dropped macro AUROC by **0.1911** (`0.7078 → 0.5167`; `cashew` fell `0.8844 → 0.1022`).
3. **Whole-image CLIP fails on micro-defects & unfamiliar industrial names:** `pcb1` achieved only `0.3022` (tiny defects invisible at 224×224 without DINOv2 ROI cropping), and CLIP scored `0.0%` on `fryum`, `macaroni2`, `pcb1–3`, and `pipe_fryum` zero-shot category recognition.
4. **Role in VISTA-VLM V7.4:** CLIP is strictly an **optional, lazily loaded, advisory ROI verifier** — NEVER a replacement for the DINOv2 spatial anomaly detector.
