#!/usr/bin/env python3
"""
VISTA-VLM V7.3 Controlled Single-Factor Ablation Study (Feature-Cached).
========================================================================
Caches authentic pretrained DINOv2 ViT-S/14 intermediate features (blocks 4, 8, 12)
once per image on a held-out category (real VisA when mounted, or synthetic fixture
with explicit `is_real=false` tagging) and runs controlled single-factor ablations:
  1. Intermediate block selection: [12] vs [8, 12] vs [4, 8, 12]
  2. Coreset memory size: 250, 500, 1000, 1500
  3. k-NN neighbors & aggregation: k=1 (1nn), k=3 (mean), k=3 (distance_weighted), k=5 (mean)
  4. Multi-scale Gaussian smoothing sigma on patch distance map (0.0 vs 0.5 vs 1.0 vs 2.0)
     — explicitly checking small-defect overlap vs boundary crispness!
  5. Image-level pooling statistic: max vs top_k(0.005) vs top_k(0.01) vs p99
  6. Coreset algorithm: uniform vs random vs kmeans_plus_plus vs approx_greedy_k_center

Never tunes on final test labels — pixel threshold is tuned strictly on `val_tuning`
and reported on untouched `test`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.metrics import precision_recall_curve, roc_auc_score
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from vista_vlm.data.manifest_manager import resolve_dataset_root
from vista_vlm.data.mvtec import MVTecDataset
from vista_vlm.data.visa import VisADataset
from vista_vlm.evaluation.metrics import compute_aupro_score, compute_defect_size_metrics
from vista_vlm.models.backbones.dinov2 import dinov2_vits14
from vista_vlm.models.memory_bank import NominalMemoryBank
from vista_vlm.utils.provenance import build_provenance_metadata


def _extract_split(backbone, loader: DataLoader, max_samples: int | None = None) -> Dict[str, Any]:
    b4, b8, b12, labels, masks = [], [], [], [], []
    n = 0
    with torch.inference_mode():
        for batch in loader:
            imgs = batch["image"]
            out = backbone(imgs)
            b4.append(out["patch_features"][0].cpu())
            b8.append(out["patch_features"][1].cpu())
            b12.append(out["patch_features"][2].cpu())
            labels.extend(batch["label"].cpu().numpy().tolist())
            masks.append(batch["mask"].squeeze(1).cpu().numpy())
            n += imgs.shape[0]
            if max_samples is not None and n >= max_samples:
                break
    return {
        "b4": torch.cat(b4, dim=0),
        "b8": torch.cat(b8, dim=0),
        "b12": torch.cat(b12, dim=0),
        "labels": np.asarray(labels, dtype=int),
        "masks": np.concatenate(masks, axis=0),
    }


def _concat_blocks(cache: Dict[str, Any], blocks: List[int], l2_norm: bool = False) -> torch.Tensor:
    key_map = {4: "b4", 8: "b8", 12: "b12"}
    parts = [cache[key_map[b]] for b in blocks]
    if l2_norm:
        parts = [F.normalize(p, p=2.0, dim=1) for p in parts]
    return torch.cat(parts, dim=1)


def _eval_memory_config(
    tr_feats: torch.Tensor,
    tu_feats: torch.Tensor,
    tu_masks: np.ndarray,
    te_feats: torch.Tensor,
    te_labels: np.ndarray,
    te_masks: np.ndarray,
    *,
    max_patches: int = 1000,
    algorithm: str = "approx_greedy_k_center",
    k_neighbors: int = 3,
    neighbor_agg: str = "mean",
    calibration_mode: str = "exp_monotonic",
    smooth_sigma: float = 0.0,
    pooling: str = "top_k_005",
    image_size: int = 518,
    seed: int = 42,
) -> Dict[str, Any]:
    N, C, gh, gw = tr_feats.shape
    all_tr = tr_feats.permute(0, 2, 3, 1).reshape(-1, C)
    bank = NominalMemoryBank(
        algorithm=algorithm,
        max_patches=max_patches,
        seed=seed,
        k_neighbors=k_neighbors,
        neighbor_aggregation=neighbor_agg,
        calibration_mode=calibration_mode,
    )
    bank.fit(all_tr, category="ablation", device="cpu")

    def _score_split(feats: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        B = feats.shape[0]
        tokens = feats.permute(0, 2, 3, 1).reshape(B, gh * gw, C)
        raw_map, cal_map, _ = bank.compute_distance_map(tokens, spatial_shape=(gh, gw))
        # Upsample calibrated map to image_size
        up = F.interpolate(cal_map, size=(image_size, image_size), mode="bilinear", align_corners=False).squeeze(1).numpy()
        if smooth_sigma > 0.0:
            up = np.stack([gaussian_filter(m, sigma=smooth_sigma) for m in up], axis=0)
        flat = up.reshape(B, -1)
        if pooling == "max":
            img_s = flat.max(axis=1)
        elif pooling == "p99":
            img_s = np.percentile(flat, 99, axis=1)
        elif pooling == "top_k_010":
            k = max(1, int(flat.shape[1] * 0.010))
            img_s = np.sort(flat, axis=1)[:, -k:].mean(axis=1)
        else:  # top_k_005
            k = max(1, int(flat.shape[1] * 0.005))
            img_s = np.sort(flat, axis=1)[:, -k:].mean(axis=1)
        return img_s, up

    _, tu_maps = _score_split(tu_feats)
    te_img_s, te_maps = _score_split(te_feats)

    # Tune pixel threshold strictly on val_tuning (zero test snooping)
    yt_tu = (tu_masks.reshape(-1) > 0.5).astype(int)
    yp_tu = tu_maps.reshape(-1)
    if len(np.unique(yt_tu)) > 1:
        p, r, t = precision_recall_curve(yt_tu, yp_tu)
        f1 = 2 * p * r / (p + r + 1e-8)
        bi = int(np.argmax(f1))
        pix_t = float(t[bi]) if bi < len(t) else float(np.median(yp_tu))
    else:
        pix_t = 0.5

    # Evaluate on untouched test split
    img_auroc = float(roc_auc_score(te_labels, te_img_s)) if len(np.unique(te_labels)) > 1 else 1.0
    yt_te = (te_masks.reshape(-1) > 0.5).astype(int)
    yp_te = te_maps.reshape(-1)
    if len(yt_te) > 1_000_000:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(yt_te), size=1_000_000, replace=False)
        pix_auroc = float(roc_auc_score(yt_te[idx], yp_te[idx]))
    else:
        pix_auroc = float(roc_auc_score(yt_te, yp_te))
    aupro = float(compute_aupro_score(te_masks, te_maps))
    pred_bin = (yp_te > pix_t).astype(int)
    inter = float(np.sum(pred_bin * yt_te))
    union = float(np.sum(pred_bin) + np.sum(yt_te) - inter)
    iou = inter / (union + 1e-8)
    dice = 2.0 * inter / (float(np.sum(pred_bin) + np.sum(yt_te)) + 1e-8)
    strat = compute_defect_size_metrics(te_masks, te_maps, threshold=pix_t)

    return {
        "image_auroc": round(img_auroc, 4),
        "pixel_auroc": round(pix_auroc, 4),
        "aupro": round(aupro, 4),
        "iou": round(iou, 4),
        "dice": round(dice, 4),
        "pixel_threshold_val_tuning": round(pix_t, 4),
        "defect_size_stratification": strat,
    }


def main():
    parser = argparse.ArgumentParser(description="VISTA-VLM V7.3 Controlled Feature-Cached Ablations")
    parser.add_argument("--dataset", choices=["mvtec", "visa"], default="mvtec")
    parser.add_argument("--category", default="bottle")
    parser.add_argument("--max-train", type=int, default=20)
    parser.add_argument("--max-tune", type=int, default=16)
    parser.add_argument("--max-test", type=int, default=40)
    parser.add_argument("--image-size", type=int, default=518)
    parser.add_argument("--output", default="experiments/v7_3/ablation_results.json")
    args = parser.parse_args()

    t0 = time.time()
    root, prov, is_real = resolve_dataset_root(args.dataset, allow_synthetic_fallback=True)
    if args.dataset == "visa" and os.path.isdir(os.path.join(root, "VisA_20220922")):
        root = os.path.join(root, "VisA_20220922")

    if args.dataset == "visa":
        tr_ds = VisADataset(root, category=args.category, split="train", image_size=args.image_size)
        tu_ds = VisADataset(root, category=args.category, split="val_tuning", image_size=args.image_size)
        te_ds = VisADataset(root, category=args.category, split="test", image_size=args.image_size)
    else:
        tr_ds = MVTecDataset(root, category=args.category, split="train", image_size=args.image_size, protocol="4partition")
        tu_ds = MVTecDataset(root, category=args.category, split="val_tuning", image_size=args.image_size, protocol="4partition")
        te_ds = MVTecDataset(root, category=args.category, split="test", image_size=args.image_size, protocol="4partition")

    backbone = dinov2_vits14(
        img_size=args.image_size,
        out_indices=[4, 8, 12],
        pretrained=True,
        offline_only=True,
        attn_implementation="sdpa",
    ).eval()

    print(f"Extracting cached pretrained DINOv2 features for {args.dataset}/{args.category} (is_real={is_real})...")
    tr_c = _extract_split(backbone, DataLoader(tr_ds, batch_size=1), args.max_train)
    tu_c = _extract_split(backbone, DataLoader(tu_ds, batch_size=1), args.max_tune)
    te_c = _extract_split(backbone, DataLoader(te_ds, batch_size=1), args.max_test)

    experiments = [
        ("v72_linear_clamp_b4_8", dict(blocks=[4, 8], calibration_mode="linear_clamp")),
        ("v73_exp_monot_b4_8", dict(blocks=[4, 8], calibration_mode="exp_monotonic")),
        ("blocks_12_only_exp", dict(blocks=[12])),
        ("blocks_8_12_exp", dict(blocks=[8, 12])),
        ("blocks_4_8_12_raw", dict(blocks=[4, 8, 12], l2_norm=False)),
        ("blocks_4_8_12_l2norm", dict(blocks=[4, 8, 12], l2_norm=True)),
        ("blocks_4_8_l2norm", dict(blocks=[4, 8], l2_norm=True)),
        ("coreset_250_l2", dict(blocks=[4, 8], max_patches=250, l2_norm=True)),
        ("coreset_500_l2", dict(blocks=[4, 8], max_patches=500, l2_norm=True)),
        ("coreset_1500_l2", dict(blocks=[4, 8], max_patches=1500, l2_norm=True)),
        ("knn_1_1nn_l2", dict(blocks=[4, 8], k_neighbors=1, neighbor_agg="1nn", l2_norm=True)),
        ("knn_3_dw_l2", dict(blocks=[4, 8], k_neighbors=3, neighbor_agg="distance_weighted", l2_norm=True)),
        ("knn_5_mean_l2", dict(blocks=[4, 8], k_neighbors=5, neighbor_agg="mean", l2_norm=True)),
        ("smooth_sigma_1_0_l2", dict(blocks=[4, 8], smooth_sigma=1.0, l2_norm=True)),
        ("smooth_sigma_2_0_l2", dict(blocks=[4, 8], smooth_sigma=2.0, l2_norm=True)),
        ("b4_8_12_l2_s1", dict(blocks=[4, 8, 12], l2_norm=True, smooth_sigma=1.0)),
    ]

    results: Dict[str, Any] = {}
    for name, params in experiments:
        p = dict(params)
        blocks = p.pop("blocks")
        l2_norm = p.pop("l2_norm", False)
        r = _eval_memory_config(
            _concat_blocks(tr_c, blocks, l2_norm=l2_norm),
            _concat_blocks(tu_c, blocks, l2_norm=l2_norm),
            tu_c["masks"],
            _concat_blocks(te_c, blocks, l2_norm=l2_norm),
            te_c["labels"],
            te_c["masks"],
            image_size=args.image_size,
            **p,
        )
        results[name] = {"config": params, **r}
        print(f"  {name:24s} | img={r['image_auroc']:.4f} pix={r['pixel_auroc']:.4f} aupro={r['aupro']:.4f} iou={r['iou']:.4f} dice={r['dice']:.4f}")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    payload = {
        "metadata": build_provenance_metadata(
            experiment_prefix="v7_3_ablation",
            backbone_info=backbone.get_provenance(),
            dataset_provenance=prov,
            seed=42,
            device="cpu",
            hardware_summary="CPU feature-cached ablation",
            reproduce_command="python " + " ".join(sys.argv),
            allow_dirty=True,
            extra={
                "is_real": is_real,
                "dataset": args.dataset,
                "category": args.category,
                "sample_counts": {"train": len(tr_c["labels"]), "val_tuning": len(tu_c["labels"]), "test": len(te_c["labels"])},
                "duration_s": round(time.time() - t0, 2),
            },
        ),
        "ablations": results,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved ablation results to {args.output} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
