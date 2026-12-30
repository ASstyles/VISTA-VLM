#!/usr/bin/env python3
"""
VISTA-VLM V8.0 Track C (VISTA-Verify) Prompt Robustness & Ensemble Evaluation.
==============================================================================
Fixes V7.4's prompt sensitivity (Template A AUROC 0.7078 vs Template B 0.5167):
  1. Uses strictly disjoint `val_select` (prompt selection) vs `test` (evaluation)
     enforced by `SplitGuard`.
  2. Compares single templates vs multi-template prompt ensembles
     (`ensemble_industrial_v8`, `ensemble_winclip_v8`) across all 12 real VisA categories.
  3. Reports raw cosine-similarity margins (explicitly NOT calibrated probabilities),
     paraphrase consistency, per-category AUROC, and 12-cat zero-shot recognition.
  4. Saves to `experiments/v8_0/clip_verify_eval.json`.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from vista_vlm.data.splits import SplitGuard, get_category_exposure_classification
from vista_vlm.data.visa import VISA_CATEGORIES, VisADataset
from vista_vlm.models.backbones.clip_vision import PretrainedCLIPModel
from vista_vlm.models.tracks import PROMPT_SUITES, VISTAVerifySubsystem
from vista_vlm.optimization.benchmark import get_hardware_summary


def main():
    os.makedirs("experiments/v8_0", exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()

    clip = PretrainedCLIPModel(offline_only=True).to(device).eval()
    verify = VISTAVerifySubsystem(enabled=True, pretrained=True, offline_only=True, allow_unavailable=False)
    verify.verifier._clip = clip

    visa_root = "data/real/visa"
    suite_names = list(PROMPT_SUITES.keys())
    max_per_class = 15

    guard = SplitGuard(experiment_id="v8_0_clip_verify")
    val_select_data: Dict[str, List[Tuple[str, int]]] = {}
    test_data: Dict[str, List[Tuple[str, int]]] = {}

    # Register disjoint splits BEFORE accessing any image
    for cat in VISA_CATEGORIES:
        vs = VisADataset(visa_root, category=cat, split="val_select", protocol="5partition", seed=42, image_size=224)
        te = VisADataset(visa_root, category=cat, split="test", protocol="5partition", seed=42, image_size=224)
        guard.register_partition(f"{cat}/val_select", [s.image_id for s in vs.samples])
        guard.register_partition(f"{cat}/test", [s.image_id for s in te.samples])

        vs_n = [(s.image_path, 0) for s in vs.samples if not s.is_anomaly][:max_per_class]
        vs_a = [(s.image_path, 1) for s in vs.samples if s.is_anomaly][:max_per_class]
        te_n = [(s.image_path, 0) for s in te.samples if not s.is_anomaly][:max_per_class]
        te_a = [(s.image_path, 1) for s in te.samples if s.is_anomaly][:max_per_class]
        val_select_data[cat] = vs_n + vs_a
        test_data[cat] = te_n + te_a
    guard.assert_all_disjoint()

    # Step 1: Select best prompt suite strictly on val_select
    guard.record_access("val_select", "prompt_selection")
    print(f"=== VISTA-VLM V8.0 CLIP Evaluation (device={device}) ===")
    print("--- Step 1: Prompt suite evaluation on val_select (selection ONLY) ---")
    val_suite_aurocs: Dict[str, Dict[str, float]] = {s: {} for s in suite_names}
    for cat in VISA_CATEGORIES:
        samples = val_select_data[cat]
        if not samples:
            continue
        im_feats = []
        y_true = []
        for path, lbl in samples:
            with Image.open(path) as im:
                im_feats.append(clip.encode_image(im.convert("RGB")).to(device))
            y_true.append(lbl)
        im_mat = torch.cat(im_feats, dim=0)
        yt = np.asarray(y_true, dtype=int)
        if len(np.unique(yt)) < 2:
            continue
        for sn in suite_names:
            n_e, a_e = verify.get_ensemble_text_features(cat, suite_name=sn, device=device)
            scores = (clip.compute_similarity(im_mat, a_e) - clip.compute_similarity(im_mat, n_e)).squeeze(-1).cpu().numpy()
            val_suite_aurocs[sn][cat] = round(float(roc_auc_score(yt, scores)), 4)

    val_macro = {sn: round(float(np.mean(list(d.values()))), 4) for sn, d in val_suite_aurocs.items() if d}
    for sn, auc in val_macro.items():
        print(f"  [val_select] {sn:28s} macro AUROC = {auc:.4f}")
    best_suite = verify.select_best_prompt_suite(val_macro, source_partition="val_select")
    print(f"Selected prompt suite (from val_select ONLY): {best_suite}")

    # Step 2: Evaluate ALL suites once on test for transparent reporting
    guard.record_access("test", "final_evaluation")
    print("--- Step 2: Evaluation on test partition ---")
    cat_prompts = [f"a photo of a {c.replace('_', ' ')}" for c in VISA_CATEGORIES]
    cat_txt_feats = clip.encode_text(cat_prompts).to(device)
    test_suite_aurocs: Dict[str, Dict[str, float]] = {s: {} for s in suite_names}
    cat_rec_ok = 0
    cat_rec_total = 0
    latencies_ms: List[float] = []
    paraphrase_deltas: List[float] = []

    for ci, cat in enumerate(VISA_CATEGORIES):
        samples = test_data[cat]
        im_feats = []
        y_true = []
        for path, lbl in samples:
            with Image.open(path) as im:
                rgb = im.convert("RGB")
                t_a = time.perf_counter()
                f = clip.encode_image(rgb).to(device)
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                latencies_ms.append((time.perf_counter() - t_a) * 1000.0)
            im_feats.append(f)
            y_true.append(lbl)
        im_mat = torch.cat(im_feats, dim=0)
        yt = np.asarray(y_true, dtype=int)

        # 12-category recognition
        csims = clip.compute_similarity(im_mat, cat_txt_feats).cpu().numpy()
        preds = np.argmax(csims, axis=1)
        cat_rec_ok += int(np.sum(preds == ci))
        cat_rec_total += len(preds)

        suite_scores: Dict[str, np.ndarray] = {}
        for sn in suite_names:
            n_e, a_e = verify.get_ensemble_text_features(cat, suite_name=sn, device=device)
            sc = (clip.compute_similarity(im_mat, a_e) - clip.compute_similarity(im_mat, n_e)).squeeze(-1).cpu().numpy()
            suite_scores[sn] = sc
            if len(np.unique(yt)) == 2:
                test_suite_aurocs[sn][cat] = round(float(roc_auc_score(yt, sc)), 4)

        if "single_template_v74_a" in suite_scores and "single_template_v74_b" in suite_scores:
            paraphrase_deltas.append(float(np.mean(np.abs(suite_scores["single_template_v74_a"] - suite_scores["single_template_v74_b"]))))

    test_macro = {sn: round(float(np.mean(list(d.values()))), 4) for sn, d in test_suite_aurocs.items() if d}
    for sn, auc in test_macro.items():
        print(f"  [test]       {sn:28s} macro AUROC = {auc:.4f}")

    ens_delta_a_b = abs(test_macro.get("single_template_v74_a", 0.0) - test_macro.get("single_template_v74_b", 0.0))
    ens_delta_e1_e2 = abs(test_macro.get("ensemble_industrial_v8", 0.0) - test_macro.get("ensemble_winclip_v8", 0.0))

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": device,
        "hardware": get_hardware_summary(device),
        "clip_provenance": clip.get_provenance(),
        "advisory_only": True,
        "metric_disclosure": "All CLIP scores are raw cosine similarities in [-1, 1], NOT calibrated probabilities.",
        "exposure_disclosure": {c: get_category_exposure_classification("visa", c) for c in VISA_CATEGORIES},
        "split_guard": guard.to_dict(),
        "selected_suite_from_val_select": best_suite,
        "val_select_macro_auroc": val_macro,
        "val_select_per_category": val_suite_aurocs,
        "test_macro_auroc": test_macro,
        "test_per_category": test_suite_aurocs,
        "single_template_spread_abs": round(ens_delta_a_b, 4),
        "ensemble_spread_abs": round(ens_delta_e1_e2, 4),
        "zero_shot_12cat_recognition_accuracy": round(cat_rec_ok / max(1, cat_rec_total), 4),
        "mean_paraphrase_margin_delta": round(float(np.mean(paraphrase_deltas)), 4) if paraphrase_deltas else None,
        "latency_ms": {
            "mean": round(float(np.mean(latencies_ms)), 2),
            "p50": round(float(np.percentile(latencies_ms, 50)), 2),
            "p95": round(float(np.percentile(latencies_ms, 95)), 2),
        },
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }

    out_path = "experiments/v8_0/clip_verify_eval.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved: {out_path} ({report['runtime_seconds']}s)")


if __name__ == "__main__":
    main()
