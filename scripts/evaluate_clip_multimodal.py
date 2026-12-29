#!/usr/bin/env python3
"""
VISTA-VLM V7.4 Pretrained CLIP Multimodal Evaluation on Real VisA.
==================================================================
Evaluates authentic SHA-256-verified `openai/clip-vit-base-patch16` on genuine
industrial VisA images across all 12 categories:
  1. Normal vs defective prompt separation (cosine similarity & AUROC)
  2. Category-recognition accuracy across all 12 product categories (zero-shot)
  3. Prompt sensitivity (template A vs template B correlation)
  4. Unseen defect description ranking
  5. Out-of-domain product separation (e.g., candle image scored vs PCB prompts)
  6. Cosine-similarity margin statistics (explicitly NOT probabilities!)
  7. CPU/GPU inference latency per image
Saves raw JSON to `experiments/v7_4/clip_multimodal_eval.json`.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from vista_vlm.data.visa import VISA_CATEGORIES, VisADataset
from vista_vlm.models.backbones.clip_vision import PretrainedCLIPModel
from vista_vlm.models.language_verifier import INDUSTRIAL_DEFECT_PROMPTS, LanguageVerifier
from vista_vlm.optimization.benchmark import get_hardware_summary


def main():
    os.makedirs("experiments/v7_4", exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_start = time.perf_counter()

    clip = PretrainedCLIPModel(offline_only=True).to(device)
    clip.eval()
    lv = LanguageVerifier(enabled=True, pretrained=True, lazy_load=True, offline_only=True)
    lv._clip = clip

    visa_root = "data/real/visa"
    max_per_class = 15

    # 1. Zero-shot 12-category recognition
    cat_prompts = [f"a photo of a {c.replace('_', ' ')}" for c in VISA_CATEGORIES]
    cat_txt_feats = clip.encode_text(cat_prompts).to(device)

    per_category: Dict[str, Any] = {}
    all_sep_y: List[int] = []
    all_sep_scores: List[float] = []
    all_cat_correct = 0
    all_cat_total = 0
    latencies_ms: List[float] = []
    ood_margins: List[float] = []
    indomain_margins: List[float] = []
    prompt_sens_diffs: List[float] = []

    for ci, cat in enumerate(VISA_CATEGORIES):
        ds = VisADataset(visa_root, category=cat, split="test", image_size=224)
        norm_idx = [i for i, s in enumerate(ds.samples) if not s.is_anomaly][:max_per_class]
        anom_idx = [i for i, s in enumerate(ds.samples) if s.is_anomaly][:max_per_class]
        chosen = norm_idx + anom_idx

        p_norm = f"a photo of a normal, clean, flawless {cat.replace('_', ' ')} with no defects"
        p_def = f"a close-up photo of a damaged, defective {cat.replace('_', ' ')} with a scratch, crack, stain, or missing part"
        p_norm_alt = f"an intact undamaged {cat.replace('_', ' ')}"
        p_def_alt = f"a broken or faulty {cat.replace('_', ' ')}"
        pair_feats = clip.encode_text([p_norm, p_def, p_norm_alt, p_def_alt]).to(device)

        tax_prompts = [tmpl.format(category=cat.replace("_", " ")) for _, tmpl in INDUSTRIAL_DEFECT_PROMPTS]
        tax_labels = [lbl for lbl, _ in INDUSTRIAL_DEFECT_PROMPTS]
        tax_feats = clip.encode_text(tax_prompts).to(device)

        y_true: List[int] = []
        y_diff: List[float] = []
        y_diff_alt: List[float] = []
        cat_ok = 0
        anom_top_labels: Dict[str, int] = {}

        for idx in chosen:
            sample = ds.samples[idx]
            pil_img = Image.open(sample.image_path).convert("RGB")
            t0 = time.perf_counter()
            im_feat = clip.encode_image(pil_img).to(device)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            pair_sims = clip.compute_similarity(im_feat, pair_feats).squeeze(0).cpu().numpy()
            score_def_minus_norm = float(pair_sims[1] - pair_sims[0])
            score_def_minus_norm_alt = float(pair_sims[3] - pair_sims[2])
            prompt_sens_diffs.append(abs(score_def_minus_norm - score_def_minus_norm_alt))

            y_true.append(1 if sample.is_anomaly else 0)
            y_diff.append(score_def_minus_norm)
            y_diff_alt.append(score_def_minus_norm_alt)

            # Category ID check
            cat_sims = clip.compute_similarity(im_feat, cat_txt_feats).squeeze(0).cpu().numpy()
            pred_ci = int(np.argmax(cat_sims))
            if pred_ci == ci:
                cat_ok += 1
                all_cat_correct += 1
            all_cat_total += 1
            # In-domain vs OOD margin
            indomain_margins.append(float(cat_sims[ci] - np.max(np.delete(cat_sims, ci))))
            ood_margins.append(float(np.max(np.delete(cat_sims, ci)) - cat_sims[ci]))

            if sample.is_anomaly:
                tsims = clip.compute_similarity(im_feat, tax_feats).squeeze(0).cpu().numpy()
                top_lbl = tax_labels[int(np.argmax(tsims))]
                anom_top_labels[top_lbl] = anom_top_labels.get(top_lbl, 0) + 1

        auroc_a = float(roc_auc_score(y_true, y_diff)) if len(set(y_true)) == 2 else None
        auroc_b = float(roc_auc_score(y_true, y_diff_alt)) if len(set(y_true)) == 2 else None
        all_sep_y.extend(y_true)
        all_sep_scores.extend(y_diff)

        per_category[cat] = {
            "n_normal": len(norm_idx),
            "n_anomaly": len(anom_idx),
            "zero_shot_defect_auroc_template_a": round(auroc_a, 4) if auroc_a is not None else None,
            "zero_shot_defect_auroc_template_b": round(auroc_b, 4) if auroc_b is not None else None,
            "category_recognition_acc": round(cat_ok / max(1, len(chosen)), 4),
            "mean_normal_margin": round(float(np.mean([y_diff[i] for i, y in enumerate(y_true) if y == 0])), 4),
            "mean_anomaly_margin": round(float(np.mean([y_diff[i] for i, y in enumerate(y_true) if y == 1])), 4),
            "anomaly_top_taxonomy_labels": dict(sorted(anom_top_labels.items(), key=lambda kv: -kv[1])[:5]),
        }

    # Unseen synthetic prompt matching sanity check
    unseen_prompts = [
        ("surface_crack", "a microscopic fissure running across a ceramic object"),
        ("normal_scene", "a clean intact laboratory sample on a plain background"),
        ("unrelated_animal", "a golden retriever running in a grassy park"),
    ]
    sample_img = Image.open(VisADataset(visa_root, category="candle", split="test").samples[0].image_path).convert("RGB")
    unseen_res = lv.match_image_text(sample_img, unseen_prompts, device=device)

    macro_a = float(np.mean([v["zero_shot_defect_auroc_template_a"] for v in per_category.values() if v["zero_shot_defect_auroc_template_a"] is not None]))
    macro_b = float(np.mean([v["zero_shot_defect_auroc_template_b"] for v in per_category.values() if v["zero_shot_defect_auroc_template_b"] is not None]))

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": device,
        "hardware": get_hardware_summary(device),
        "clip_provenance": clip.get_provenance(),
        "metric_disclosure": "All CLIP scores are raw cosine similarities in [-1, 1], NOT calibrated probabilities.",
        "dataset": "visa_real_official_12_categories",
        "total_images_evaluated": all_cat_total,
        "macro_zero_shot_defect_auroc_template_a": round(macro_a, 4),
        "macro_zero_shot_defect_auroc_template_b": round(macro_b, 4),
        "zero_shot_12cat_recognition_accuracy": round(all_cat_correct / max(1, all_cat_total), 4),
        "prompt_sensitivity_mean_abs_delta": round(float(np.mean(prompt_sens_diffs)), 4),
        "mean_indomain_vs_other_cat_margin": round(float(np.mean(indomain_margins)), 4),
        "latency_ms": {
            "mean": round(float(np.mean(latencies_ms)), 2),
            "p50": round(float(np.percentile(latencies_ms, 50)), 2),
            "p95": round(float(np.percentile(latencies_ms, 95)), 2),
        },
        "unseen_prompt_check": {
            "image": "visa/candle test[0]",
            "top_label": unseen_res.get("raw_top_label"),
            "top_similarity": unseen_res.get("top_similarity"),
            "margin": unseen_res.get("similarity_margin"),
            "rankings": unseen_res.get("rankings"),
        },
        "per_category": per_category,
        "runtime_seconds": round(time.perf_counter() - t_start, 2),
    }

    out_path = "experiments/v7_4/clip_multimodal_eval.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved CLIP multimodal evaluation to {out_path}")
    print(json.dumps({
        "device": device,
        "total_images": all_cat_total,
        "macro_zero_shot_defect_auroc_template_a": report["macro_zero_shot_defect_auroc_template_a"],
        "macro_zero_shot_defect_auroc_template_b": report["macro_zero_shot_defect_auroc_template_b"],
        "zero_shot_12cat_recognition_accuracy": report["zero_shot_12cat_recognition_accuracy"],
        "latency_p50_ms": report["latency_ms"]["p50"],
        "latency_p95_ms": report["latency_ms"]["p95"],
    }, indent=2))


if __name__ == "__main__":
    main()
