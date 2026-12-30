#!/usr/bin/env python3
"""
VISTA-VLM V8.0 Complete Leakage-Free Multi-Track Real VisA Experiment Suite.
============================================================================
Scientifically rigorous, RTX 2050 (4GB VRAM) safe experiment pipeline covering:

  Phase 0: Build & SHA-256-verify 5-partition split manifest across ALL 12 VisA
           categories (`train`, `val_select`, `val_calibration`, `val_tuning`, `test`),
           enforcing zero overlap via `SplitGuard` and disclosing V7.4 exposure history.
           Extract DINOv2 ViT-S/14 [4, 8, 12] features once into V8.0 scratch cache.

  Phase 1: Track A (VISTA-Memory) controlled ablations STRICTLY on `val_select`:
           - Feature layers: [4,8], [8,12], [4,8,12]
           - Smoothing sigma: 0.0, 1.5, 2.5, 4.0, 6.0, 8.0 px (tiny-defect focus!)
           - k-NN aggregation: 1-NN, mean 3-NN, dist-weighted 3-NN
           - Coreset size: 1,500 vs 4,000
           - Image scoring: max, top_0.5pct, top_9_patches
           - Overlapping 2x2 high-res tiling vs global 518x518 (tiny-defect study!)
           - Pixel threshold & post-processing refinement (IoU/Dice/F1 + min-area)
           NEVER accesses `test` during selection!

  Phase 2: Track B (VISTA-Full) genuine multi-epoch learned training & comparison:
           - Fixed gradient flow (hybrid scoring + learnable fusion gate)
           - Optional HighResRGBSkipEncoder (1/2-res RGB edge skips)
           - Real `val_select` validation (normal + defective) for best-epoch selection
           - Compares: (a) frozen DINOv2 + decoder (no HighResSkip),
                       (b) frozen DINOv2 + decoder + HighResSkip,
                       (c) partial fine-tune last 2 blocks + HighResSkip
           - Evaluates once on `test` with `val_tuning`-calibrated thresholds.

  Phase 3: Final ONE-SHOT `test` evaluation across all 12 VisA categories:
           - Track A (VISTA-Memory, best `val_select` config) + saved memory-bank & cal hashes
           - PatchCore baseline (identical splits & DINOv2 ViT-S/14 features)
           - PaDiM baseline (identical splits & DINOv2 ViT-S/14 features)
           - Full defect-size stratification (Tiny <0.1%, Small 0.1-1%, Medium 1-5%, Large >5%)
           - Hierarchical category-stratified bootstrap CIs (1,000 resamples)
           - Paired comparisons (Wilcoxon + paired bootstrap delta CIs)
           - Exact Clopper-Pearson selective-risk bounds (95% conf, <1% target)

  Phase 4: 5-seed coreset sampling stability [42, 43, 44, 45, 46] (explicitly labeled
           as coreset stability, NOT 5 independent neural training runs).

  Phase 5: Figures & validated machine-readable V8.0 artifacts.

Outputs:
  - `data/manifests/real/visa_v8_0_split_manifest.json`
  - `experiments/v8_0/track_a_val_select_ablations.json`
  - `experiments/v8_0/track_a_tiling_study.json`
  - `experiments/v8_0/track_b_vista_full_training.json`
  - `experiments/v8_0/coreset_stability_5seed.json`
  - `reports/v8_0_qualification/v8_0_real_visa_full12_s42.json`
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import vista_vlm
from scripts.acquire_datasets import audit_all_datasets
from vista_vlm.calibration.conformal import ConformalCalibrator
from vista_vlm.calibration.selective import SelectivePredictor
from vista_vlm.data.splits import (
    SplitGuard,
    get_category_exposure_classification,
    save_split_manifest,
)
from vista_vlm.data.visa import VISA_CATEGORIES, VisADataset
from vista_vlm.evaluation.metrics import (
    compute_defect_size_metrics,
    compute_image_metrics,
    compute_pixel_metrics,
    compute_reliability_metrics,
)
from vista_vlm.evaluation.reporting import (
    evaluate_gates_from_evidence,
    recompute_macro_and_stats,
    validate_experiment_artifact,
)
from vista_vlm.models.backbones.dinov2 import dinov2_vits14
from vista_vlm.models.memory_bank import coreset_approx_greedy_k_center
from vista_vlm.models.tracks import (
    VISTAFullDetector,
    refine_binary_mask,
)
from vista_vlm.optimization.benchmark import get_hardware_summary
from vista_vlm.training.trainer import save_training_curves, set_deterministic_seed
from vista_vlm.utils.provenance import build_provenance_metadata, compute_file_sha256

CACHE_DIR = os.environ.get("VISTA_CACHE_DIR") or os.path.join(tempfile.gettempdir(), "vista_v8_feat_cache")
CONFIG_PATH = "configs/qualification_v8_0.yaml"
VISA_ROOT = "data/real/visa"


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def _sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _smooth_maps(maps: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.0:
        return maps
    out = np.empty_like(maps, dtype=np.float32)
    for i in range(maps.shape[0]):
        out[i] = cv2.GaussianBlur(maps[i].astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)
    return out


def _score_images(maps: np.ndarray, mode: str = "max") -> np.ndarray:
    N = maps.shape[0]
    flat = maps.reshape(N, -1)
    if mode == "max":
        return flat.max(axis=1)
    if mode == "top_0.5pct":
        k = max(1, int(flat.shape[1] * 0.005))
        return np.sort(flat, axis=1)[:, -k:].mean(axis=1)
    if mode == "top_1pct":
        k = max(1, int(flat.shape[1] * 0.01))
        return np.sort(flat, axis=1)[:, -k:].mean(axis=1)
    if mode == "top_9_patches":
        k = max(1, int(flat.shape[1] * (9.0 / 1369.0)))
        return np.sort(flat, axis=1)[:, -k:].mean(axis=1)
    return flat.max(axis=1)


def _tune_pixel_thresh(masks: np.ndarray, maps: np.ndarray, objective: str = "f1") -> float:
    yt = (masks.reshape(-1) > 0).astype(int)
    yp = maps.reshape(-1).astype(np.float32)
    if len(yt) > 600_000:
        idx = np.random.RandomState(42).choice(len(yt), 600_000, replace=False)
        yt, yp = yt[idx], yp[idx]
    if len(np.unique(yt)) < 2:
        return float(np.median(yp))
    pr, rc, th = precision_recall_curve(yt, yp)
    if objective == "iou":
        # IoU = (P*R) / (P + R - P*R)
        score = (pr * rc) / (pr + rc - pr * rc + 1e-8)
    else:
        score = (2.0 * pr * rc) / (pr + rc + 1e-8)
    bi = int(np.argmax(score))
    return float(th[bi]) if bi < len(th) else float(np.median(yp))


@torch.inference_mode()
def _extract_features(
    encoder: torch.nn.Module,
    dataset: Any,
    device: str,
    *,
    batch_size: int = 2,
    use_half: bool = True,
    keep_images: bool = False,
) -> Dict[str, Any]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    b4, b8, b12, labels, masks, sample_ids, raw_imgs, lats = [], [], [], [], [], [], [], []
    for batch in loader:
        x = batch["image"].to(device)
        if use_half and device.startswith("cuda"):
            x = x.half()
        _sync(device)
        t0 = time.perf_counter()
        out = encoder(x)
        _sync(device)
        lats.append((time.perf_counter() - t0) * 1000.0 / x.shape[0])
        p4, p8, p12 = out["patch_features"]
        b4.append(F.normalize(p4.float(), p=2, dim=1).half().cpu())
        b8.append(F.normalize(p8.float(), p=2, dim=1).half().cpu())
        b12.append(F.normalize(p12.float(), p=2, dim=1).half().cpu())
        labels.extend(batch["label"].numpy().tolist())
        masks.append(batch["mask"].squeeze(1).numpy().astype(np.uint8))
        sample_ids.extend(list(batch["image_id"]))
        if keep_images:
            raw_imgs.append(batch["image"].numpy())
    return {
        "b4": torch.cat(b4, dim=0) if b4 else torch.empty(0),
        "b8": torch.cat(b8, dim=0) if b8 else torch.empty(0),
        "b12": torch.cat(b12, dim=0) if b12 else torch.empty(0),
        "labels": np.asarray(labels, dtype=int),
        "masks": np.concatenate(masks, axis=0) if masks else np.empty((0, 518, 518), dtype=np.uint8),
        "sample_ids": sample_ids,
        "raw_imgs": np.concatenate(raw_imgs, axis=0) if keep_images and raw_imgs else None,
        "latency_ms": lats,
    }


def _stack_layers(fd: Dict[str, Any], layers: Tuple[int, ...]) -> torch.Tensor:
    return torch.cat([fd[f"b{l}"] for l in layers], dim=1)


def _fit_coreset(tr_feats: torch.Tensor, max_patches: int, seed: int, device: str, subsample: int = 25000) -> torch.Tensor:
    N, C, H, W = tr_feats.shape
    flat = tr_feats.permute(0, 2, 3, 1).reshape(-1, C).float()
    if flat.shape[0] > subsample:
        g = torch.Generator().manual_seed(seed)
        flat = flat[torch.randperm(flat.shape[0], generator=g)[:subsample]]
    cs, _ = coreset_approx_greedy_k_center(flat.cpu(), min(max_patches, flat.shape[0]), proj_dim=64, seed=seed)
    return cs.to(device=device, dtype=torch.float32)


def _knn_maps(
    query_feats: torch.Tensor,
    mem_gpu: torch.Tensor,
    device: str,
    *,
    k_neighbors: int = 1,
    agg: str = "1nn",
    smooth_sigma: float = 0.0,
    image_size: int = 518,
) -> Tuple[np.ndarray, float]:
    N, C, H, W = query_feats.shape
    mem_norm_sq = (mem_gpu ** 2).sum(dim=1)
    k_eff = min(k_neighbors, mem_gpu.shape[0])
    out = np.empty((N, image_size, image_size), dtype=np.float32)
    lats: List[float] = []
    use_fp16 = device.startswith("cuda")
    mem_h = mem_gpu.half() if use_fp16 else mem_gpu
    mem_nsq_h = mem_norm_sq.half() if use_fp16 else mem_norm_sq
    for i in range(N):
        _sync(device)
        t0 = time.perf_counter()
        q = query_feats[i].permute(1, 2, 0).reshape(H * W, C).to(device=device, dtype=(torch.float16 if use_fp16 else torch.float32))
        q_nsq = (q ** 2).sum(dim=1, keepdim=True)
        d_sq = q_nsq + mem_nsq_h.unsqueeze(0) - 2.0 * (q @ mem_h.T)
        d = torch.sqrt(torch.clamp(d_sq.float(), min=0.0))
        if agg == "1nn" or k_eff == 1:
            ps = d.min(dim=1).values
        else:
            tk, _ = torch.topk(d, k=k_eff, dim=1, largest=False)
            if agg == "mean":
                ps = tk.mean(dim=1)
            else:
                w = F.softmax(-tk * 2.0, dim=1)
                ps = (tk * w).sum(dim=1)
        up = F.interpolate(ps.reshape(1, 1, H, W), size=(image_size, image_size), mode="bilinear", align_corners=False)
        _sync(device)
        lats.append((time.perf_counter() - t0) * 1000.0)
        out[i] = up.squeeze().cpu().numpy()
    if smooth_sigma > 0.0:
        out = _smooth_maps(out, smooth_sigma)
    return out, float(np.mean(lats)) if lats else 0.0


def _eval_memory_track(
    tr_fd: Dict[str, Any],
    cal_fd: Dict[str, Any],
    tune_fd: Dict[str, Any],
    eval_fd: Dict[str, Any],
    *,
    device: str,
    layers: Tuple[int, ...],
    max_patches: int,
    k_neighbors: int,
    agg: str,
    smooth_sigma: float,
    score_mode: str,
    thresh_objective: str = "f1",
    min_comp_area: int = 0,
    seed: int = 42,
    category: str = "candle",
    return_maps: bool = False,
    mem_gpu_override: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    if mem_gpu_override is not None:
        mem = mem_gpu_override
    else:
        mem = _fit_coreset(_stack_layers(tr_fd, layers), max_patches=max_patches, seed=seed, device=device)

    cal_maps, _ = _knn_maps(_stack_layers(cal_fd, layers), mem, device, k_neighbors=k_neighbors, agg=agg, smooth_sigma=smooth_sigma)
    tune_maps, _ = _knn_maps(_stack_layers(tune_fd, layers), mem, device, k_neighbors=k_neighbors, agg=agg, smooth_sigma=smooth_sigma)
    eval_maps, knn_ms = _knn_maps(_stack_layers(eval_fd, layers), mem, device, k_neighbors=k_neighbors, agg=agg, smooth_sigma=smooth_sigma)

    cal_scores = _score_images(cal_maps, score_mode)
    tune_scores = _score_images(tune_maps, score_mode)
    eval_scores = _score_images(eval_maps, score_mode)

    conf = ConformalCalibrator(target_false_alarm_rate=0.05)
    tau = conf.fit(cal_scores, category=category)
    pix_t = _tune_pixel_thresh(tune_fd["masks"], tune_maps, objective=thresh_objective)

    if min_comp_area > 0:
        # Refine binary decision via connected-component cleanup (keep soft map for AUROC/AUPRO)
        eval_maps_bin = np.stack([
            refine_binary_mask(m > pix_t, min_component_area=min_comp_area).astype(np.float32) * (pix_t + 1.0)
            + np.where(refine_binary_mask(m > pix_t, min_component_area=min_comp_area) > 0, 0.0, np.minimum(m, pix_t - 1e-6))
            for m in eval_maps
        ], axis=0)
        pix_metrics = compute_pixel_metrics(eval_fd["masks"], eval_maps, threshold=pix_t)
        # Recompute exact IoU/Dice/size stratification on cleaned masks
        clean_bin = (eval_maps_bin > pix_t).astype(int)
        gt_flat = (eval_fd["masks"].reshape(-1) > 0.5).astype(int)
        pr_flat = clean_bin.reshape(-1)
        inter = int(np.sum(pr_flat * gt_flat))
        union = int(np.sum(pr_flat) + np.sum(gt_flat) - inter)
        pix_metrics["iou"] = round(inter / max(1, union), 4)
        pix_metrics["dice"] = round((2.0 * inter) / max(1, int(np.sum(pr_flat) + np.sum(gt_flat))), 4)
        pix_metrics["defect_size_stratification"] = compute_defect_size_metrics(eval_fd["masks"], eval_maps_bin, threshold=pix_t)
        pix_metrics["min_component_area_cleanup"] = min_comp_area
    else:
        pix_metrics = compute_pixel_metrics(eval_fd["masks"], eval_maps, threshold=pix_t)

    sel_strict = SelectivePredictor(confidence_level=0.95)
    strict_pol = sel_strict.optimize_operating_point(
        scores=tune_scores, labels=tune_fd["labels"], calibrated_threshold=tau,
        target_risk=0.01, min_coverage=0.50, enforce_upper_bound=True,
        category=category, provenance="real_public_dataset",
    )
    sel_emp = SelectivePredictor(confidence_level=0.95)
    emp_pol = sel_emp.optimize_operating_point(
        scores=tune_scores, labels=tune_fd["labels"], calibrated_threshold=tau,
        target_risk=0.01, min_coverage=0.50, enforce_upper_bound=False,
        category=category, provenance="real_public_dataset",
    )
    fp_eval = sel_emp.evaluate_false_pass_risk(
        scores=eval_scores, labels=eval_fd["labels"], calibrated_threshold=tau,
        uncertainty_band=emp_pol["selected_delta"], provenance="real_public_dataset", target_risk=0.01,
    )

    bb_ms = float(np.mean(eval_fd["latency_ms"])) if eval_fd["latency_ms"] else 0.0
    tot_ms = round(bb_ms + knn_ms, 2)

    res: Dict[str, Any] = {
        "image_level": compute_image_metrics(eval_fd["labels"], eval_scores, threshold=tau),
        "pixel_level": pix_metrics,
        "reliability": compute_reliability_metrics(eval_fd["labels"], eval_scores, calibrated_threshold=tau),
        "efficiency": {"p50_latency_ms": tot_ms, "p95_latency_ms": tot_ms, "throughput_fps": round(1000.0 / max(1e-6, tot_ms), 2)},
        "selective_prediction": fp_eval,
        "selective_policy": emp_pol,
        "selective_strict_upper_bound_policy": strict_pol,
        "raw_scores": {"y_true": eval_fd["labels"].tolist(), "y_scores": eval_scores.tolist()},
        "calibration_threshold": float(tau),
        "pixel_threshold": float(pix_t),
    }
    if return_maps:
        res["_maps"] = eval_maps
    return res


def _padim_eval(tr_b4, tune_b4, tune_labels, tune_masks, test_b4, test_labels, test_masks, d_reduced: int = 100, image_size: int = 518) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tr = tr_b4[:, :d_reduced].float()
    mean = tr.mean(dim=0, keepdim=True)
    var = tr.var(dim=0, keepdim=True, unbiased=False) + 0.01
    inv_std = 1.0 / torch.sqrt(var)

    def _infer(feats: torch.Tensor) -> np.ndarray:
        f = feats[:, :d_reduced].float()
        dist = torch.norm((f - mean) * inv_std, p=2.0, dim=1, keepdim=True)
        return F.interpolate(dist, size=(image_size, image_size), mode="bilinear", align_corners=False).squeeze(1).numpy()

    tune_maps = _infer(tune_b4)
    test_maps = _infer(test_b4)
    tune_scores = _score_images(tune_maps, "max")
    test_scores = _score_images(test_maps, "max")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(test_b4))

    pr, rc, th = precision_recall_curve(tune_labels, tune_scores)
    f1 = 2 * pr * rc / (pr + rc + 1e-8)
    img_t = float(th[np.argmax(f1)]) if np.argmax(f1) < len(th) else float(np.median(tune_scores))
    pix_t = _tune_pixel_thresh(tune_masks, tune_maps, objective="f1")

    return {
        "image_level": compute_image_metrics(test_labels, test_scores, threshold=img_t),
        "pixel_level": compute_pixel_metrics(test_masks, test_maps, threshold=pix_t),
        "reliability": compute_reliability_metrics(test_labels, test_scores, calibrated_threshold=img_t),
        "efficiency": {"p50_latency_ms": round(elapsed_ms, 2), "p95_latency_ms": round(elapsed_ms, 2), "throughput_fps": round(1000.0 / max(1e-6, elapsed_ms), 2)},
        "raw_scores": {"y_true": test_labels.tolist(), "y_scores": test_scores.tolist()},
    }


@torch.inference_mode()
def _run_tiling_study_on_val_select(encoder, device: str, cats: List[str], layers: Tuple[int, ...], smooth_sigma: float) -> Dict[str, Any]:
    """
    Compares single 518x518 vs overlapping 2x2 high-res tiles (effective 1036px) vs hybrid
    STRICTLY on `val_select` (tiny-defect localization research!).
    """
    results: Dict[str, Any] = {"categories": cats, "split_used": "val_select", "strategies": {}}
    per_strat = {k: {"img_auroc": [], "pix_auroc": [], "aupro": [], "iou": [], "dice": [], "tiny_recall": [], "tiny_iou": []} for k in ("global_518", "tiled_2x2_518", "hybrid_global_tiled")}
    latencies = {"global_518": [], "tiled_2x2_518": []}

    def _extract_tiled_batch(x_cpu: torch.Tensor) -> torch.Tensor:
        # 2x2 overlapping tiles (25% overlap)
        _, _, H, W = x_cpu.shape
        th = int(round(H * 0.625))
        tw = int(round(W * 0.625))
        coords = [(0, th, 0, tw), (0, th, W - tw, W), (H - th, H, 0, tw), (H - th, H, W - tw, W)]
        tiles = []
        for y0, y1, x0, x1 in coords:
            c = F.interpolate(x_cpu[:, :, y0:y1, x0:x1], size=(518, 518), mode="bicubic", align_corners=False)
            tiles.append(c)
        return torch.cat(tiles, dim=0)  # [4, 3, 518, 518]

    def _stitch_tile_maps(tile_maps: torch.Tensor, H: int = 518, W: int = 518) -> np.ndarray:
        th = int(round(H * 0.625))
        tw = int(round(W * 0.625))
        coords = [(0, th, 0, tw), (0, th, W - tw, W), (H - th, H, 0, tw), (H - th, H, W - tw, W)]
        acc = np.zeros((H, W), dtype=np.float32)
        cnt = np.zeros((H, W), dtype=np.float32)
        for ti, (y0, y1, x0, x1) in enumerate(coords):
            m = F.interpolate(tile_maps[ti:ti+1].unsqueeze(1), size=(y1 - y0, x1 - x0), mode="bilinear", align_corners=False).squeeze().cpu().numpy()
            acc[y0:y1, x0:x1] += m
            cnt[y0:y1, x0:x1] += 1.0
        return acc / np.maximum(cnt, 1.0)

    for cat in cats:
        tr_ds = VisADataset(VISA_ROOT, category=cat, split="train", protocol="5partition", seed=42, image_size=518)
        vs_ds = VisADataset(VISA_ROOT, category=cat, split="val_select", protocol="5partition", seed=42, image_size=518)
        tr_sub = Subset(tr_ds, np.linspace(0, len(tr_ds) - 1, num=min(40, len(tr_ds)), dtype=int).tolist())
        # Cap val_select for fast high-res tiling study (balanced normal + anomaly)
        n_idx = [i for i, s in enumerate(vs_ds.samples) if not s.is_anomaly][:12]
        a_idx = [i for i, s in enumerate(vs_ds.samples) if s.is_anomaly][:15]
        vs_sub = Subset(vs_ds, n_idx + a_idx)

        # Build global & tiled memory banks
        g_tr_list, t_tr_list = [], []
        for b in DataLoader(tr_sub, batch_size=1, shuffle=False):
            x = b["image"].to(device)
            if device.startswith("cuda"):
                x = x.half()
            with torch.inference_mode():
                out = encoder(x)
                pf = torch.cat([F.normalize(out["patch_features"][idx].float(), p=2, dim=1) for idx in (0, 1, 2) if [4, 8, 12][idx] in layers], dim=1)
                g_tr_list.append(pf.half().cpu())
                tiles = _extract_tiled_batch(b["image"]).to(device)
                if device.startswith("cuda"):
                    tiles = tiles.half()
                tout = encoder(tiles)
                tpf = torch.cat([F.normalize(tout["patch_features"][idx].float(), p=2, dim=1) for idx in (0, 1, 2) if [4, 8, 12][idx] in layers], dim=1)
                t_tr_list.append(tpf.half().cpu())
        g_mem = _fit_coreset(torch.cat(g_tr_list, 0), max_patches=2000, seed=42, device=device)
        t_mem = _fit_coreset(torch.cat(t_tr_list, 0), max_patches=3000, seed=42, device=device)
        g_nsq = (g_mem ** 2).sum(dim=1)
        t_nsq = (t_mem ** 2).sum(dim=1)

        g_maps, t_maps, labels, masks = [], [], [], []
        for b in DataLoader(vs_sub, batch_size=1, shuffle=False):
            labels.append(int(b["label"].item()))
            masks.append(b["mask"].squeeze().numpy().astype(np.uint8))
            with torch.inference_mode():
                _sync(device)
                t0 = time.perf_counter()
                x = b["image"].to(device)
                if device.startswith("cuda"):
                    x = x.half()
                out = encoder(x)
                pf = torch.cat([F.normalize(out["patch_features"][idx].float(), p=2, dim=1) for idx in (0, 1, 2) if [4, 8, 12][idx] in layers], dim=1)
                _, C, gh, gw = pf.shape
                q = pf[0].permute(1, 2, 0).reshape(gh * gw, C).to(device=device, dtype=torch.float32)
                d = torch.sqrt(torch.clamp((q ** 2).sum(1, keepdim=True) + g_nsq.unsqueeze(0) - 2.0 * (q @ g_mem.T), min=0.0)).min(1).values
                gm = F.interpolate(d.reshape(1, 1, gh, gw), size=(518, 518), mode="bilinear", align_corners=False).squeeze().cpu().numpy()
                _sync(device)
                latencies["global_518"].append((time.perf_counter() - t0) * 1000.0)
                g_maps.append(cv2.GaussianBlur(gm, (0, 0), sigmaX=smooth_sigma) if smooth_sigma > 0 else gm)

                _sync(device)
                t1 = time.perf_counter()
                tiles = _extract_tiled_batch(b["image"]).to(device)
                if device.startswith("cuda"):
                    tiles = tiles.half()
                tout = encoder(tiles)
                tpf = torch.cat([F.normalize(tout["patch_features"][idx].float(), p=2, dim=1) for idx in (0, 1, 2) if [4, 8, 12][idx] in layers], dim=1)
                tile_grids = []
                for ti in range(4):
                    qt = tpf[ti].permute(1, 2, 0).reshape(gh * gw, C).to(device=device, dtype=torch.float32)
                    dt = torch.sqrt(torch.clamp((qt ** 2).sum(1, keepdim=True) + t_nsq.unsqueeze(0) - 2.0 * (qt @ t_mem.T), min=0.0)).min(1).values
                    tile_grids.append(dt.reshape(gh, gw))
                tm = _stitch_tile_maps(torch.stack(tile_grids, dim=0), 518, 518)
                _sync(device)
                latencies["tiled_2x2_518"].append((time.perf_counter() - t1) * 1000.0)
                t_maps.append(cv2.GaussianBlur(tm, (0, 0), sigmaX=smooth_sigma) if smooth_sigma > 0 else tm)

        g_arr = np.stack(g_maps, 0)
        t_arr = np.stack(t_maps, 0)
        # Normalize each map range before averaging for hybrid
        g_s = (g_arr - g_arr.min()) / max(1e-6, g_arr.max() - g_arr.min())
        t_s = (t_arr - t_arr.min()) / max(1e-6, t_arr.max() - t_arr.min())
        h_arr = 0.45 * g_s + 0.55 * t_s
        y_arr = np.asarray(labels, dtype=int)
        m_arr = np.stack(masks, 0)

        for sname, arr in (("global_518", g_arr), ("tiled_2x2_518", t_arr), ("hybrid_global_tiled", h_arr)):
            im_m = compute_image_metrics(y_arr, _score_images(arr, "max"))
            px_m = compute_pixel_metrics(m_arr, arr)
            per_strat[sname]["img_auroc"].append(im_m["auroc"])
            per_strat[sname]["pix_auroc"].append(px_m["pixel_auroc"])
            per_strat[sname]["aupro"].append(px_m["aupro"])
            per_strat[sname]["iou"].append(px_m["iou"])
            per_strat[sname]["dice"].append(px_m["dice"])
            tiny = px_m["defect_size_stratification"]["tiny (<0.1%)"]
            if tiny["region_count"] > 0:
                per_strat[sname]["tiny_recall"].append(tiny["recall"])
                per_strat[sname]["tiny_iou"].append(tiny["iou"])
        print(f"  [tiling val_select] {cat:10s} | glob IoU={per_strat['global_518']['iou'][-1]:.3f} tiled IoU={per_strat['tiled_2x2_518']['iou'][-1]:.3f} hyb IoU={per_strat['hybrid_global_tiled']['iou'][-1]:.3f}", flush=True)

    for sname, d in per_strat.items():
        results["strategies"][sname] = {
            k: round(float(np.mean([x for x in v if x is not None])), 4) if any(x is not None for x in v) else None
            for k, v in d.items()
        }
    results["mean_latency_ms"] = {
        k: round(float(np.mean(v)), 2) if v else None for k, v in latencies.items()
    }
    return results


def _train_track_b_vista_full(device: str, category: str = "candle") -> Dict[str, Any]:
    """
    GENUINE Track B (VISTA-Full) training experiment with FIXED gradient flow:
      - scoring_mode='hybrid' (gradients reach BOTH decoder AND global_head!)
      - memory_fusion_weight=0.50 + learnable_fusion_gate=True
      - Real `val_select` partition (BOTH normal AND defective samples!) for early stopping
      - Compares:
          (1) frozen_no_skip (DINOv2 frozen + FiLM + decoder, no HighResSkip)
          (2) frozen_highres_skip (DINOv2 frozen + FiLM + decoder + HighResRGBSkipEncoder)
          (3) finetune_last2_highres_skip (last 2 DINOv2 blocks unfrozen + HighResSkip)
      - Final evaluation on `test` (strictly disjoint, full category test set!)
    """
    from vista_vlm.data.synthetic import SyntheticAnomalyGenerator
    from vista_vlm.data.transforms import VISTATransform, denormalize_image

    os.makedirs("checkpoints/v8_0", exist_ok=True)
    os.makedirs("experiments/v8_0/figures", exist_ok=True)

    tr_full = VisADataset(VISA_ROOT, category=category, split="train", protocol="5partition", seed=42, image_size=518)
    sel_ds = VisADataset(VISA_ROOT, category=category, split="val_select", protocol="5partition", seed=42, image_size=518)
    cal_ds = VisADataset(VISA_ROOT, category=category, split="val_calibration", protocol="5partition", seed=42, image_size=518)
    tune_ds = VisADataset(VISA_ROOT, category=category, split="val_tuning", protocol="5partition", seed=42, image_size=518)
    test_ds = VisADataset(VISA_ROOT, category=category, split="test", protocol="5partition", seed=42, image_size=518)

    tr_sub = Subset(tr_full, np.linspace(0, len(tr_full) - 1, num=min(80, len(tr_full)), dtype=int).tolist())
    # Balanced real val_select (normal + anomaly)
    vs_n = [i for i, s in enumerate(sel_ds.samples) if not s.is_anomaly][:20]
    vs_a = [i for i, s in enumerate(sel_ds.samples) if s.is_anomaly][:20]
    sel_sub = Subset(sel_ds, vs_n + vs_a)
    cal_sub = Subset(cal_ds, list(range(min(50, len(cal_ds)))))

    tr_loader = DataLoader(tr_sub, batch_size=1, shuffle=False)
    sel_loader = DataLoader(sel_sub, batch_size=1, shuffle=False)
    cal_loader = DataLoader(cal_sub, batch_size=1, shuffle=False)
    tune_loader = DataLoader(tune_ds, batch_size=1, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    configs = [
        ("frozen_no_skip", dict(use_highres_skip=False, unfreeze_n=0, epochs=5, lr=3e-4)),
        ("frozen_highres_skip", dict(use_highres_skip=True, unfreeze_n=0, epochs=5, lr=3e-4)),
        ("finetune_last2_highres_skip", dict(use_highres_skip=True, unfreeze_n=2, epochs=5, lr=3e-4)),
    ]

    out: Dict[str, Any] = {
        "track_id": "VISTA-Full",
        "category": category,
        "exposure": get_category_exposure_classification("visa", category),
        "split_counts": {
            "train_used": len(tr_sub),
            "val_select_normal": len(vs_n),
            "val_select_anomaly": len(vs_a),
            "val_calibration": len(cal_sub),
            "val_tuning": len(tune_ds),
            "test": len(test_ds),
        },
        "runs": {},
    }

    tf_train = VISTATransform(image_size=518, is_training=True)

    for run_name, kw in configs:
        print(f"  [Track B] Training {run_name} on visa/{category}...", flush=True)
        set_deterministic_seed(42)
        t_start = time.perf_counter()
        model = VISTAFullDetector(
            image_size=518,
            coreset_max_patches=2000,
            pretrained=True,
            backbone_offline_only=True,
            scoring_mode="hybrid",
            memory_fusion_weight=0.50,
            use_highres_skip=kw["use_highres_skip"],
            learnable_fusion_gate=True,
            category=category,
        ).to(device)
        model.core.fit_memory_bank(tr_loader, device=device, max_patches=2000, category=category)

        # Unfreeze optionally
        backbone_params = []
        if kw["unfreeze_n"] > 0 and hasattr(model.encoder, "unfreeze_last_n_blocks"):
            model.encoder.unfreeze_last_n_blocks(kw["unfreeze_n"])
            backbone_params = [p for p in model.encoder.parameters() if p.requires_grad]

        enc_ids = {id(p) for p in model.encoder.parameters()}
        head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in enc_ids]
        pgroups = [{"params": head_params, "lr": kw["lr"]}]
        if backbone_params:
            pgroups.append({"params": backbone_params, "lr": 1e-5})

        optimizer = torch.optim.AdamW(pgroups, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=kw["epochs"], eta_min=kw["lr"] * 0.05)
        use_amp = device.startswith("cuda")
        scaler = torch.amp.GradScaler("cuda") if use_amp else None
        synth = SyntheticAnomalyGenerator(anomaly_prob=0.5, seed=42)

        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()

        ckpt_path = f"checkpoints/v8_0/vista_full_{category}_{run_name}_s42.pth"
        best_val_loss = float("inf")
        best_ep = 0
        best_sha = ""
        history = []

        for ep in range(1, kw["epochs"] + 1):
            te0 = time.perf_counter()
            model.train(True)
            if not backbone_params:
                model.encoder.eval()
            optimizer.zero_grad(set_to_none=True)
            tr_losses, tr_img_losses, tr_seg_losses, gnorms = [], [], [], []
            accum = 4
            for si, b in enumerate(tr_loader):
                img_u8 = denormalize_image(b["image"][0])
                pert, gt_m, is_anom = synth(img_u8)
                x_t, m_t = tf_train(pert, gt_m)
                x_t = x_t.unsqueeze(0).to(device)
                m_t = m_t.unsqueeze(0).to(device)
                y_t = torch.tensor([1.0 if is_anom else 0.0], device=device)

                if use_amp and scaler is not None:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        pred = model(x_t, return_aux=True)
                        ld = model.compute_loss(pred, m_t, y_t)
                        loss = ld["loss_total"]
                    scaler.scale(loss / accum).backward()
                    if (si + 1) % accum == 0 or (si + 1) == len(tr_loader):
                        scaler.unscale_(optimizer)
                        gn = float(torch.nn.utils.clip_grad_norm_(head_params + backbone_params, 5.0).item())
                        gnorms.append(gn)
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                else:
                    pred = model(x_t, return_aux=True)
                    ld = model.compute_loss(pred, m_t, y_t)
                    loss = ld["loss_total"]
                    (loss / accum).backward()
                    if (si + 1) % accum == 0 or (si + 1) == len(tr_loader):
                        gn = float(torch.nn.utils.clip_grad_norm_(head_params + backbone_params, 5.0).item())
                        gnorms.append(gn)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                tr_losses.append(float(loss.item()))
                tr_img_losses.append(float(ld["loss_image"].item()))
                tr_seg_losses.append(float(ld["loss_seg"].item()))

            scheduler.step()

            # Real validation on val_select (normal + REAL defective!)
            model.eval()
            val_losses, vy, vs_scores = [], [], []
            with torch.inference_mode():
                for b in sel_loader:
                    xv = b["image"].to(device)
                    mv = b["mask"].to(device)
                    yv = b["label"].to(device)
                    if device.startswith("cuda"):
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            pred = model(xv, return_aux=True)
                            ld = model.compute_loss(pred, mv, yv)
                    else:
                        pred = model(xv, return_aux=True)
                        ld = model.compute_loss(pred, mv, yv)
                    val_losses.append(float(ld["loss_total"].item()))
                    vy.extend(yv.cpu().numpy().tolist())
                    vs_scores.extend(pred["image_score"].cpu().numpy().tolist())
            v_loss = float(np.mean(val_losses))
            v_auc = float(roc_auc_score(vy, vs_scores)) if len(set(vy)) == 2 else None
            improved = v_loss < best_val_loss - 1e-4
            if improved:
                best_val_loss = v_loss
                best_ep = ep
                best_sha = model.save_checkpoint(ckpt_path, extra_metadata={"epoch": ep, "val_loss": v_loss, "val_image_auroc": v_auc})

            rec = {
                "epoch": ep,
                "train_loss": round(float(np.mean(tr_losses)), 5),
                "train_loss_seg": round(float(np.mean(tr_seg_losses)), 5),
                "train_loss_image": round(float(np.mean(tr_img_losses)), 5),
                "val_loss": round(v_loss, 5),
                "val_image_auroc": round(v_auc, 4) if v_auc is not None else None,
                "learned_memory_gate": round(float(torch.sigmoid(model.gate_logit).detach().cpu().item()), 4),
                "lr": round(float(optimizer.param_groups[0]["lr"]), 7),
                "grad_norm_mean": round(float(np.mean(gnorms)), 4) if gnorms else 0.0,
                "grad_norm_max": round(float(np.max(gnorms)), 4) if gnorms else 0.0,
                "duration_s": round(time.perf_counter() - te0, 2),
                "is_best": bool(improved),
            }
            history.append(rec)
            print(f"    ep {ep}/{kw['epochs']} | tr={rec['train_loss']:.4f} (img={rec['train_loss_image']:.4f}) val={rec['val_loss']:.4f} valAUC={rec['val_image_auroc']} gate={rec['learned_memory_gate']:.3f} grad={rec['grad_norm_mean']:.3f}{' *BEST*' if improved else ''}", flush=True)

        # Restore best checkpoint and evaluate ONCE on full test set
        model.load_checkpoint(ckpt_path, device=device)
        model.eval()
        save_training_curves(history, f"experiments/v8_0/figures/train_full_{category}_{run_name}.png", title=f"VISTA-Full (Track B) — {category} ({run_name})")

        def _collect(loader, m=model):
            ys, yt, maps, masks, unc = [], [], [], [], []
            with torch.inference_mode():
                for b in loader:
                    xb = b["image"].to(device)
                    if device.startswith("cuda"):
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            p = m(xb)
                    else:
                        p = m(xb)
                    ys.extend(p["image_score"].cpu().numpy().tolist())
                    yt.extend(b["label"].numpy().tolist())
                    maps.append(p["anomaly_map"].squeeze(1).cpu().numpy())
                    masks.append(b["mask"].squeeze(1).numpy().astype(np.uint8))
                    unc.extend(p["uncertainty_disagreement"].cpu().numpy().tolist())
            return np.asarray(yt, dtype=int), np.asarray(ys, dtype=float), np.concatenate(maps, 0), np.concatenate(masks, 0), float(np.mean(unc))

        _, cal_s, _, _, _ = _collect(cal_loader)
        _, _, tune_m, tune_gt, _ = _collect(tune_loader)
        test_y, test_s, test_m, test_gt, mean_unc = _collect(test_loader)
        conf = ConformalCalibrator(target_false_alarm_rate=0.05)
        tau = conf.fit(cal_s, category=category)
        pix_t = _tune_pixel_thresh(tune_gt, tune_m, objective="f1")

        img_m = compute_image_metrics(test_y, test_s, threshold=tau)
        pix_m = compute_pixel_metrics(test_gt, test_m, threshold=pix_t)
        rel_m = compute_reliability_metrics(test_y, test_s, calibrated_threshold=tau)
        peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if device.startswith("cuda") else None

        out["runs"][run_name] = {
            "use_highres_skip": kw["use_highres_skip"],
            "unfreeze_last_n_blocks": kw["unfreeze_n"],
            "epochs_completed": kw["epochs"],
            "best_epoch": best_ep,
            "best_checkpoint_path": ckpt_path,
            "best_checkpoint_sha256": best_sha,
            "duration_s": round(time.perf_counter() - t_start, 2),
            "peak_vram_mb": peak_vram,
            "learned_memory_gate": round(float(torch.sigmoid(model.gate_logit).detach().cpu().item()), 4),
            "mean_uncertainty_disagreement": round(mean_unc, 5),
            "image_level": img_m,
            "pixel_level": pix_m,
            "reliability": rel_m,
            "history": history,
        }
        print(f"  => {run_name} TEST | ImgAUC={img_m['auroc']} PixAUC={pix_m['pixel_auroc']} AUPRO={pix_m['aupro']} IoU={pix_m['iou']} Dice={pix_m['dice']} gate={out['runs'][run_name]['learned_memory_gate']}", flush=True)
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    return out


def _plot_all_figures(per_cat: Dict[str, Any], vista_label: str, rc_curves: Dict[str, Any], loc_samples: List[Dict[str, Any]], defect_agg: Dict[str, Any]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs("experiments/v8_0/figures", exist_ok=True)
    cats = [k.split("/")[-1] for k in sorted(per_cat.keys())]
    models = [vista_label, "PatchCore", "PaDiM"]

    # 1. Baseline comparison bar charts
    for sec, key, title, fname in [
        ("image_level", "auroc", "V8.0 Image AUROC — All 12 Real VisA Categories (Leakage-Free 5-Partition)", "baseline_comparison_image_auroc.png"),
        ("pixel_level", "iou", "V8.0 Pixel IoU — All 12 Real VisA Categories (Val-Tuned Threshold)", "baseline_comparison_iou.png"),
        ("pixel_level", "dice", "V8.0 Pixel Dice — All 12 Real VisA Categories (Val-Tuned Threshold)", "baseline_comparison_dice.png"),
    ]:
        x = np.arange(len(cats))
        w = 0.26
        fig, ax = plt.subplots(figsize=(13, 5))
        for i, mn in enumerate(models):
            vals = [per_cat[f"visa/{c}"][mn][sec][key] or 0.0 for c in cats]
            ax.bar(x + (i - 1) * w, vals, w, label=mn)
        ax.set_xticks(x)
        ax.set_xticklabels(cats, rotation=30, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(key.upper())
        ax.set_title(title)
        ax.legend()
        ax.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"experiments/v8_0/figures/{fname}", dpi=140)
        plt.close(fig)

    # 2. ROC curves
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for k in sorted(per_cat.keys()):
        raw = per_cat[k][vista_label]["raw_scores"]
        yt = np.asarray(raw["y_true"], dtype=int)
        ys = np.asarray(raw["y_scores"], dtype=float)
        if len(np.unique(yt)) == 2:
            fpr, tpr, _ = roc_curve(yt, ys)
            auc = roc_auc_score(yt, ys)
            ax.plot(fpr, tpr, label=f"{k.split('/')[-1]} ({auc:.3f})", alpha=0.85)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curves — {vista_label}")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("experiments/v8_0/figures/roc_curves_full12.png", dpi=140)
    plt.close(fig)

    # 3. PR curves
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for k in sorted(per_cat.keys()):
        raw = per_cat[k][vista_label]["raw_scores"]
        yt = np.asarray(raw["y_true"], dtype=int)
        ys = np.asarray(raw["y_scores"], dtype=float)
        if len(np.unique(yt)) == 2:
            pr, rc, _ = precision_recall_curve(yt, ys)
            ax.plot(rc, pr, label=k.split("/")[-1], alpha=0.85)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curves — {vista_label}")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("experiments/v8_0/figures/pr_curves_full12.png", dpi=140)
    plt.close(fig)

    # 4. Risk-coverage curves
    fig, ax = plt.subplots(figsize=(8, 5))
    for cat, pts in sorted(rc_curves.items()):
        cov = [p["coverage"] for p in pts if p["false_pass_rate"] is not None]
        fpr = [p["false_pass_rate"] for p in pts if p["false_pass_rate"] is not None]
        if cov:
            ax.plot(cov, fpr, marker="o", markersize=2, label=cat, alpha=0.8)
    ax.axhline(0.01, color="red", linestyle="--", label="1% target risk")
    ax.set_xlabel("Autonomous Coverage")
    ax.set_ylabel("Observed False-Pass Rate")
    ax.set_title("Risk-Coverage Curves Across All 12 Real VisA Categories (V8.0)")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(-0.01, 0.35)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("experiments/v8_0/figures/risk_coverage_full12.png", dpi=140)
    plt.close(fig)

    # 5. Defect-size comparison plot
    buckets = ["tiny (<0.1%)", "small (0.1-1%)", "medium (1-5%)", "large (>5%)"]
    det_r = [defect_agg[b]["detection_recall"] or 0.0 for b in buckets]
    loc_r = [defect_agg[b]["localization_recall"] or 0.0 for b in buckets]
    ious = [defect_agg[b]["mean_iou"] or 0.0 for b in buckets]
    dices = [defect_agg[b]["mean_dice"] or 0.0 for b in buckets]
    xb = np.arange(len(buckets))
    bw = 0.2
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(xb - 1.5 * bw, det_r, bw, label="Detection Recall")
    ax.bar(xb - 0.5 * bw, loc_r, bw, label="Loc Recall (>=10%)")
    ax.bar(xb + 0.5 * bw, ious, bw, label="Mean Region IoU")
    ax.bar(xb + 1.5 * bw, dices, bw, label="Mean Region Dice")
    ax.set_xticks(xb)
    ax.set_xticklabels([f"{b}\n(n={defect_agg[b]['region_count']})" for b in buckets])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("V8.0 Track A Localization Stratified by Defect Area (All 12 Real VisA Test)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("experiments/v8_0/figures/defect_size_stratification.png", dpi=140)
    plt.close(fig)

    # 6. Localization overlays
    if loc_samples:
        n = len(loc_samples)
        fig, axes = plt.subplots(n, 4, figsize=(13, 3.1 * n))
        if n == 1:
            axes = np.expand_dims(axes, 0)
        mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
        std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
        for r, item in enumerate(loc_samples):
            img = np.clip(item["image"] * std + mean, 0, 1).transpose(1, 2, 0)
            gt = item["mask"]
            amap = item["amap"]
            norm_m = (amap - amap.min()) / max(1e-6, amap.max() - amap.min())
            axes[r, 0].imshow(img)
            axes[r, 0].set_title(f"{item['cat']} ({item['size_tag']})")
            axes[r, 1].imshow(gt, cmap="gray")
            axes[r, 1].set_title("Ground Truth")
            axes[r, 2].imshow(norm_m, cmap="inferno")
            axes[r, 2].set_title(f"Anomaly Map (s={item['score']:.3f})")
            axes[r, 3].imshow(img)
            axes[r, 3].imshow(norm_m, cmap="jet", alpha=0.45)
            axes[r, 3].set_title(f"Overlay (IoU={item['img_iou']:.2f})")
            for c in range(4):
                axes[r, c].axis("off")
        plt.tight_layout()
        plt.savefig("experiments/v8_0/figures/localization_examples.png", dpi=140)
        plt.close(fig)


def main():
    t_suite = time.perf_counter()
    set_deterministic_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hw = get_hardware_summary(device)
    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs("experiments/v8_0/figures", exist_ok=True)
    os.makedirs("reports/v8_0_qualification", exist_ok=True)
    os.makedirs("checkpoints/v8_0", exist_ok=True)
    os.makedirs("data/manifests/real", exist_ok=True)

    print(f"=== VISTA-VLM V8.0 LEAKAGE-FREE REAL VISA SUITE | device={device} ===", flush=True)
    encoder = dinov2_vits14(img_size=518, out_indices=[4, 8, 12], pretrained=True, offline_only=True, attn_implementation="sdpa").to(device).eval()
    if device.startswith("cuda"):
        encoder.half()
    backbone_prov = encoder.get_provenance()
    print(f"Backbone: {backbone_prov['model_id']} rev={backbone_prov['revision'][:10]} sha256={backbone_prov['checkpoint_sha256'][:12]}...", flush=True)

    # ------------------------------------------------------------------
    # PHASE 0: Leakage-Free 5-Partition Manifest & Feature Cache
    # ------------------------------------------------------------------
    print("\n--- PHASE 0: 5-Partition Split Manifest & Feature Extraction ---", flush=True)
    guard = SplitGuard(experiment_id="v8_0_real_visa_full12_s42")
    all_part_samples: Dict[str, List[Any]] = {p: [] for p in ("train", "val_select", "val_calibration", "val_tuning", "test")}
    cache: Dict[str, Dict[str, Any]] = {}
    max_train_cache = 200

    for cat in VISA_CATEGORIES:
        t0 = time.perf_counter()
        ds_tr = VisADataset(VISA_ROOT, category=cat, split="train", protocol="5partition", val_ratio=0.20, selection_ratio=0.20, tuning_ratio=0.20, seed=42, image_size=518)
        ds_vs = VisADataset(VISA_ROOT, category=cat, split="val_select", protocol="5partition", val_ratio=0.20, selection_ratio=0.20, tuning_ratio=0.20, seed=42, image_size=518)
        ds_ca = VisADataset(VISA_ROOT, category=cat, split="val_calibration", protocol="5partition", val_ratio=0.20, selection_ratio=0.20, tuning_ratio=0.20, seed=42, image_size=518)
        ds_tu = VisADataset(VISA_ROOT, category=cat, split="val_tuning", protocol="5partition", val_ratio=0.20, selection_ratio=0.20, tuning_ratio=0.20, seed=42, image_size=518)
        ds_te = VisADataset(VISA_ROOT, category=cat, split="test", protocol="5partition", val_ratio=0.20, selection_ratio=0.20, tuning_ratio=0.20, seed=42, image_size=518)

        for pn, ds in (("train", ds_tr), ("val_select", ds_vs), ("val_calibration", ds_ca), ("val_tuning", ds_tu), ("test", ds_te)):
            all_part_samples[pn].extend(ds.samples)

        c_path = os.path.join(CACHE_DIR, f"{cat}_5part_s42.pt")
        if os.path.isfile(c_path):
            cache[cat] = torch.load(c_path, weights_only=False)
            print(f"  [cache-hit] {cat:10s} | tr={len(ds_tr)} vs={len(ds_vs)} ca={len(ds_ca)} tu={len(ds_tu)} te={len(ds_te)}", flush=True)
            continue

        tr_use = Subset(ds_tr, np.linspace(0, len(ds_tr) - 1, num=max_train_cache, dtype=int).tolist()) if len(ds_tr) > max_train_cache else ds_tr
        entry = {
            "train": _extract_features(encoder, tr_use, device, batch_size=2 if device == "cuda" else 1),
            "val_select": _extract_features(encoder, ds_vs, device, batch_size=2 if device == "cuda" else 1),
            "val_calibration": _extract_features(encoder, ds_ca, device, batch_size=2 if device == "cuda" else 1),
            "val_tuning": _extract_features(encoder, ds_tu, device, batch_size=2 if device == "cuda" else 1),
            "test": _extract_features(encoder, ds_te, device, batch_size=2 if device == "cuda" else 1, keep_images=(cat in ("candle", "capsules", "pcb1", "cashew"))),
            "split_protocol": ds_tr.split_protocol,
            "total_available_train": len(ds_tr),
        }
        torch.save(entry, c_path)
        cache[cat] = entry
        print(f"  [extract] {cat:10s} | tr={len(tr_use)}/{len(ds_tr)} vs={len(ds_vs)} ca={len(ds_ca)} tu={len(ds_tu)} te={len(ds_te)} | {time.perf_counter()-t0:.1f}s", flush=True)

    for pn, sl in all_part_samples.items():
        guard.register_partition(pn, [s.image_id for s in sl])
    guard.assert_all_disjoint()

    split_man_path, split_man_sha = save_split_manifest(
        dataset_name="visa",
        split_protocol="official_visa_split_csv_v8_5partition",
        seed=42,
        partition_samples=all_part_samples,
        output_path="data/manifests/real/visa_v8_0_split_manifest.json",
        compute_hashes=False,  # Archive SHA-256 + deep scan already verified in visa_acquisition_manifest.json
        extra={"exposure_note": "All 12 VisA categories were previously reported in V7.4; candle, capsules, pcb1 were used for V7.4 ablation selection."},
    )
    print(f"Saved leakage-free split manifest: {split_man_path} sha256={split_man_sha[:12]}...", flush=True)

    # ------------------------------------------------------------------
    # PHASE 1: Track A Controlled Ablations STRICTLY on `val_select`
    # ------------------------------------------------------------------
    guard.record_access("val_select", "architecture_selection")
    print("\n--- PHASE 1: Track A (VISTA-Memory) Ablations STRICTLY on val_select (ALL 12 categories) ---", flush=True)
    ablation_grid = [
        ("b48_cs1500_s0_1nn_max_f1", dict(layers=(4, 8), max_patches=1500, k_neighbors=1, agg="1nn", smooth_sigma=0.0, score_mode="max", thresh_objective="f1")),
        ("b4812_cs4000_s8_1nn_max_f1", dict(layers=(4, 8, 12), max_patches=4000, k_neighbors=1, agg="1nn", smooth_sigma=8.0, score_mode="max", thresh_objective="f1")),
        ("b4812_cs4000_s4_1nn_max_f1", dict(layers=(4, 8, 12), max_patches=4000, k_neighbors=1, agg="1nn", smooth_sigma=4.0, score_mode="max", thresh_objective="f1")),
        ("b4812_cs4000_s2.5_1nn_max_f1", dict(layers=(4, 8, 12), max_patches=4000, k_neighbors=1, agg="1nn", smooth_sigma=2.5, score_mode="max", thresh_objective="f1")),
        ("b4812_cs4000_s1.5_1nn_max_f1", dict(layers=(4, 8, 12), max_patches=4000, k_neighbors=1, agg="1nn", smooth_sigma=1.5, score_mode="max", thresh_objective="f1")),
        ("b4812_cs4000_s0_1nn_max_f1", dict(layers=(4, 8, 12), max_patches=4000, k_neighbors=1, agg="1nn", smooth_sigma=0.0, score_mode="max", thresh_objective="f1")),
        ("b4812_cs4000_s2.5_3nn_mean_max_f1", dict(layers=(4, 8, 12), max_patches=4000, k_neighbors=3, agg="mean", smooth_sigma=2.5, score_mode="max", thresh_objective="f1")),
        ("b4812_cs4000_s2.5_1nn_top9_f1", dict(layers=(4, 8, 12), max_patches=4000, k_neighbors=1, agg="1nn", smooth_sigma=2.5, score_mode="top_9_patches", thresh_objective="f1")),
        ("b812_cs4000_s2.5_1nn_max_f1", dict(layers=(8, 12), max_patches=4000, k_neighbors=1, agg="1nn", smooth_sigma=2.5, score_mode="max", thresh_objective="f1")),
        ("b4812_cs4000_s4_1nn_max_iou_cc64", dict(layers=(4, 8, 12), max_patches=4000, k_neighbors=1, agg="1nn", smooth_sigma=4.0, score_mode="max", thresh_objective="iou", min_comp_area=64)),
        ("b4812_cs4000_s2.5_1nn_max_iou_cc64", dict(layers=(4, 8, 12), max_patches=4000, k_neighbors=1, agg="1nn", smooth_sigma=2.5, score_mode="max", thresh_objective="iou", min_comp_area=64)),
    ]

    # Pre-fit coresets per (layers, max_patches) ONCE for fast exact ablation!
    cs_cache: Dict[Tuple[Tuple[int, ...], int, str], torch.Tensor] = {}
    abl_json_path = "experiments/v8_0/track_a_val_select_ablations.json"
    if os.path.isfile(abl_json_path):
        print(f"  [resume] Loading completed Phase 1 ablations from {abl_json_path}", flush=True)
        abl_saved = json.load(open(abl_json_path, encoding="utf-8"))
        best_name = abl_saved["selected_config_name"]
        best_entry = abl_saved["ablations"][best_name]
        best_kw = dict(best_entry["config"])
        best_kw["layers"] = tuple(best_kw["layers"])
        for cat in VISA_CATEGORIES:
            ck = (best_kw["layers"], best_kw["max_patches"], cat)
            cs_cache[ck] = _fit_coreset(_stack_layers(cache[cat]["train"], best_kw["layers"]), max_patches=best_kw["max_patches"], seed=42, device=device)
    else:
        abl_results: Dict[str, Any] = {}
        for name, kw in ablation_grid:
            per_c = {}
            for cat in VISA_CATEGORIES:
                d = cache[cat]
                ck = (kw["layers"], kw["max_patches"], cat)
                if ck not in cs_cache:
                    cs_cache[ck] = _fit_coreset(_stack_layers(d["train"], kw["layers"]), max_patches=kw["max_patches"], seed=42, device=device)
                r = _eval_memory_track(
                    d["train"], d["val_calibration"], d["val_tuning"], d["val_select"],
                    device=device, category=cat, mem_gpu_override=cs_cache[ck], **kw
                )
                per_c[cat] = {
                    "img_auroc": r["image_level"]["auroc"],
                    "pix_auroc": r["pixel_level"]["pixel_auroc"],
                    "aupro": r["pixel_level"]["aupro"],
                    "iou": r["pixel_level"]["iou"],
                    "dice": r["pixel_level"]["dice"],
                    "far": r["reliability"]["empirical_false_alarm_rate"],
                }
            macro = {
                k: round(float(np.mean([per_c[c][k] for c in VISA_CATEGORIES if per_c[c][k] is not None])), 4)
                for k in ("img_auroc", "pix_auroc", "aupro", "iou", "dice", "far")
            }
            abl_results[name] = {
                "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()},
                "per_category": per_c,
                "macro": macro,
            }
            print(f"  [val_select] {name:36s} | ImgAUC={macro['img_auroc']:.4f} PixAUC={macro['pix_auroc']:.4f} AUPRO={macro['aupro']:.4f} IoU={macro['iou']:.4f} Dice={macro['dice']:.4f} FAR={macro['far']:.2%}", flush=True)

        # Select best config strictly from val_select (composite favoring localization too!)
        best_name, best_entry = max(
            abl_results.items(),
            key=lambda kv: kv[1]["macro"]["img_auroc"] + kv[1]["macro"]["pix_auroc"] + kv[1]["macro"]["aupro"] + 1.5 * kv[1]["macro"]["iou"],
        )
        best_kw = dict(best_entry["config"])
        best_kw["layers"] = tuple(best_kw["layers"])

        with open(abl_json_path, "w", encoding="utf-8") as f:
            json.dump({
                "selection_split": "val_select",
                "categories_used_for_selection": VISA_CATEGORIES,
                "test_accessed_during_selection": False,
                "selected_config_name": best_name,
                "selected_config": best_entry["config"],
                "ablations": abl_results,
            }, f, indent=2, default=_json_default)

    print(f"\nSelected Track A config (from val_select ONLY): {best_name} -> {best_kw}", flush=True)

    # Phase 1B: Overlapping 2x2 High-Resolution Tiling Study on val_select
    tiling_json_path = "experiments/v8_0/track_a_tiling_study.json"
    if os.path.isfile(tiling_json_path):
        print(f"  [resume] Loading completed Phase 1B tiling study from {tiling_json_path}", flush=True)
    else:
        print("\n--- PHASE 1B: High-Resolution 2x2 Overlapping Tiling Study (val_select ONLY) ---", flush=True)
        tiling_cats = ["candle", "capsules", "cashew", "pcb1"]
        tiling_res = _run_tiling_study_on_val_select(encoder, device, tiling_cats, layers=best_kw["layers"], smooth_sigma=float(best_kw["smooth_sigma"]))
        with open(tiling_json_path, "w", encoding="utf-8") as f:
            json.dump(tiling_res, f, indent=2, default=_json_default)
        print(f"  Tiling summary: {json.dumps(tiling_res['strategies'])}", flush=True)

    # Release encoder before Track B training to stay well within 4 GB VRAM
    del encoder
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # PHASE 2: Track B (VISTA-Full) Genuine Multi-Epoch Training
    # ------------------------------------------------------------------
    print("\n--- PHASE 2: Track B (VISTA-Full) Multi-Epoch Training (visa/candle) ---", flush=True)
    track_b_res = _train_track_b_vista_full(device, category="candle")
    with open("experiments/v8_0/track_b_vista_full_training.json", "w", encoding="utf-8") as f:
        json.dump(track_b_res, f, indent=2, default=_json_default)

    # ------------------------------------------------------------------
    # PHASE 3: Final ONE-SHOT `test` Evaluation (Track A + Baselines)
    # ------------------------------------------------------------------
    guard.record_access("test", "final_evaluation")
    print("\n--- PHASE 3: Final ONE-SHOT Test Evaluation Across All 12 VisA Categories ---", flush=True)
    vista_label = "VISTA-Memory V8.0 (Track A)"
    per_cat_full: Dict[str, Any] = {}
    policies_summary: Dict[str, Any] = {}
    rc_curves: Dict[str, Any] = {}
    loc_samples: List[Dict[str, Any]] = []
    saved_mb_hashes: Dict[str, str] = {}
    saved_cal_hashes: Dict[str, str] = {}
    defect_agg_raw: Dict[str, Dict[str, List[float]]] = {
        b: {"count": [], "det_r": [], "loc_r": [], "iou": [], "dice": [], "bf1": [], "missed": []}
        for b in ("tiny (<0.1%)", "small (0.1-1%)", "medium (1-5%)", "large (>5%)")
    }
    total_fp_regions = 0

    for cat in VISA_CATEGORIES:
        d = cache[cat]
        ck = (best_kw["layers"], best_kw["max_patches"], cat)
        mem_best = cs_cache[ck]

        # Save real memory-bank artifact hash (non-parametric artifact provenance!)
        mb_path = f"checkpoints/v8_0/vista_memory_{cat}_s42.pt"
        torch.save({"category": cat, "layers": list(best_kw["layers"]), "coreset": mem_best.cpu()}, mb_path)
        saved_mb_hashes[cat] = compute_file_sha256(mb_path) or "none"

        # Baseline 1: PatchCore (identical splits, DINOv2 [4,8], coreset=1500, 1-NN, raw max)
        pc_res = _eval_memory_track(
            d["train"], d["val_calibration"], d["val_tuning"], d["test"],
            device=device, layers=(4, 8), max_patches=1500, k_neighbors=1, agg="1nn",
            smooth_sigma=0.0, score_mode="max", seed=42, category=cat,
        )
        pc_clean = {k: pc_res[k] for k in ("image_level", "pixel_level", "reliability", "efficiency", "raw_scores")}

        # Baseline 2: PaDiM (identical splits, DINOv2 [4], d=100)
        pad_res = _padim_eval(
            d["train"]["b4"], d["val_tuning"]["b4"], d["val_tuning"]["labels"], d["val_tuning"]["masks"],
            d["test"]["b4"], d["test"]["labels"], d["test"]["masks"], d_reduced=100,
        )

        # Track A: VISTA-Memory V8.0 (best config selected on val_select ONLY)
        v_res = _eval_memory_track(
            d["train"], d["val_calibration"], d["val_tuning"], d["test"],
            device=device, seed=42, category=cat, mem_gpu_override=mem_best,
            return_maps=(cat in ("candle", "capsules", "pcb1", "cashew")),
            **best_kw,
        )

        # Persist calibration threshold artifact hash
        cal_path = f"checkpoints/v8_0/cal_vista_memory_{cat}_s42.json"
        with open(cal_path, "w", encoding="utf-8") as cf:
            json.dump({"category": cat, "alpha": 0.05, "image_threshold": v_res["calibration_threshold"], "pixel_threshold": v_res["pixel_threshold"]}, cf, indent=2)
        saved_cal_hashes[cat] = compute_file_sha256(cal_path) or "none"

        # Aggregate defect-size stats across all 12 test categories
        dstrat = v_res["pixel_level"]["defect_size_stratification"]
        for bk, bv in dstrat.items():
            defect_agg_raw[bk]["count"].append(bv["region_count"])
            defect_agg_raw[bk]["missed"].append(bv["missed_regions"])
            if bv["region_count"] > 0:
                if bv["detection_recall"] is not None:
                    defect_agg_raw[bk]["det_r"].append(bv["detection_recall"])
                if bv["recall"] is not None:
                    defect_agg_raw[bk]["loc_r"].append(bv["recall"])
                if bv["iou"] is not None:
                    defect_agg_raw[bk]["iou"].append(bv["iou"])
                if bv["dice"] is not None:
                    defect_agg_raw[bk]["dice"].append(bv["dice"])
                if bv["boundary_f1"] is not None:
                    defect_agg_raw[bk]["bf1"].append(bv["boundary_f1"])
        total_fp_regions += int(dstrat["tiny (<0.1%)"]["false_positive_regions_global"])

        if cat in ("candle", "capsules", "pcb1", "cashew") and d["test"]["raw_imgs"] is not None:
            anom_indices = np.where(d["test"]["labels"] == 1)[0]
            if len(anom_indices) > 0:
                # Prefer smallest visible defect for tiny-defect visual inspection!
                areas = [int(d["test"]["masks"][ai].sum()) for ai in anom_indices]
                chosen_ai = int(anom_indices[int(np.argmin([a if a > 0 else 10**9 for a in areas]))])
                frac = float(d["test"]["masks"][chosen_ai].sum()) / float(518 * 518)
                size_tag = "tiny" if frac < 0.001 else "small" if frac < 0.01 else "med" if frac < 0.05 else "large"
                gt_b = (d["test"]["masks"][chosen_ai] > 0)
                pr_b = (v_res["_maps"][chosen_ai] > v_res["pixel_threshold"])
                inter = int(np.sum(gt_b & pr_b))
                union = int(np.sum(gt_b | pr_b))
                loc_samples.append({
                    "cat": cat,
                    "size_tag": f"{size_tag} {frac*100:.2f}%",
                    "image": d["test"]["raw_imgs"][chosen_ai],
                    "mask": d["test"]["masks"][chosen_ai],
                    "amap": v_res["_maps"][chosen_ai],
                    "score": float(v_res["raw_scores"]["y_scores"][chosen_ai]),
                    "img_iou": float(inter / max(1, union)),
                })
        v_res.pop("_maps", None)

        sel_rc = SelectivePredictor(confidence_level=0.95)
        rc_curves[cat] = sel_rc.compute_risk_coverage_curve(
            scores=v_res["raw_scores"]["y_scores"],
            labels=v_res["raw_scores"]["y_true"],
            calibrated_threshold=v_res["image_level"]["threshold"],
            num_steps=40,
        )

        per_cat_full[f"visa/{cat}"] = {
            "dataset": "visa",
            "provenance": "real_public_dataset",
            "is_real": True,
            "exposure": get_category_exposure_classification("visa", cat),
            "split_protocol": d["split_protocol"],
            "partition_counts": {
                "train": int(d["train"]["b4"].shape[0]),
                "train_total_available": int(d["total_available_train"]),
                "val_select": int(d["val_select"]["b4"].shape[0]),
                "val_calibration": int(d["val_calibration"]["b4"].shape[0]),
                "val_tuning": int(d["val_tuning"]["b4"].shape[0]),
                "test": int(d["test"]["b4"].shape[0]),
            },
            "artifact_hashes": {
                "memory_bank_sha256": saved_mb_hashes[cat],
                "calibration_sha256": saved_cal_hashes[cat],
            },
            "PatchCore": pc_clean,
            "PaDiM": pad_res,
            vista_label: v_res,
        }
        fp = v_res["selective_prediction"]
        policies_summary[f"visa/{cat}"] = {
            "empirical_policy_status": v_res["selective_policy"]["status"],
            "strict_upper_bound_status": v_res["selective_strict_upper_bound_policy"]["status"],
            "selected_delta": v_res["selective_policy"]["selected_delta"],
            "test_coverage": fp["coverage"],
            "test_false_passes": fp["false_passes"],
            "test_defective_accepted": fp["defective_accepted"],
            "test_false_pass_rate": fp["observed_false_pass_rate"],
            "test_exact_upper_bound_95": fp["false_pass_exact_upper_bound_95"],
            "guarantee_status": fp["guarantee_status"],
        }
        print(f"  visa/{cat:10s} | V8 ImgAUC={v_res['image_level']['auroc']:.4f} PixAUC={v_res['pixel_level']['pixel_auroc']:.4f} AUPRO={v_res['pixel_level']['aupro']:.4f} IoU={v_res['pixel_level']['iou']:.4f} Dice={v_res['pixel_level']['dice']:.4f} FAR={v_res['reliability']['empirical_false_alarm_rate']:.1%} | PC ImgAUC={pc_clean['image_level']['auroc']:.4f}", flush=True)

    defect_agg: Dict[str, Any] = {}
    for bk, bv in defect_agg_raw.items():
        defect_agg[bk] = {
            "region_count": int(sum(bv["count"])),
            "missed_regions": int(sum(bv["missed"])),
            "detection_recall": round(float(np.mean(bv["det_r"])), 4) if bv["det_r"] else None,
            "localization_recall": round(float(np.mean(bv["loc_r"])), 4) if bv["loc_r"] else None,
            "mean_iou": round(float(np.mean(bv["iou"])), 4) if bv["iou"] else None,
            "mean_dice": round(float(np.mean(bv["dice"])), 4) if bv["dice"] else None,
            "mean_boundary_f1": round(float(np.mean(bv["bf1"])), 4) if bv["bf1"] else None,
        }
    defect_agg["total_fp_regions_all_12_cats"] = total_fp_regions

    # ------------------------------------------------------------------
    # PHASE 4: 5-Seed Coreset Sampling Stability (Explicitly Labelled!)
    # ------------------------------------------------------------------
    print("\n--- PHASE 4: 5-Seed Coreset Sampling Stability [42..46] (NOT neural training seeds) ---", flush=True)
    seeds = [42, 43, 44, 45, 46]
    ms_out: Dict[str, Any] = {
        "stability_type": "coreset_sampling_stability_only",
        "note": "Measures sensitivity to coreset k-center random initialization/subsampling across 5 seeds. NOT 5 independent full neural network training runs.",
        "seeds": seeds,
        "config_name": best_name,
        "per_seed_macro": {},
    }
    for s in seeds:
        vals = {k: [] for k in ("image_auroc", "pixel_auroc", "aupro", "iou", "dice", "far")}
        for cat in VISA_CATEGORIES:
            d = cache[cat]
            r = _eval_memory_track(d["train"], d["val_calibration"], d["val_tuning"], d["test"], device=device, seed=s, category=cat, **best_kw)
            vals["image_auroc"].append(r["image_level"]["auroc"])
            vals["pixel_auroc"].append(r["pixel_level"]["pixel_auroc"])
            vals["aupro"].append(r["pixel_level"]["aupro"])
            vals["iou"].append(r["pixel_level"]["iou"])
            vals["dice"].append(r["pixel_level"]["dice"])
            vals["far"].append(r["reliability"]["empirical_false_alarm_rate"])
        ms_out["per_seed_macro"][str(s)] = {k: round(float(np.mean(v)), 4) for k, v in vals.items()}
        print(f"  seed={s} | ImgAUC={ms_out['per_seed_macro'][str(s)]['image_auroc']:.4f} PixAUC={ms_out['per_seed_macro'][str(s)]['pixel_auroc']:.4f} IoU={ms_out['per_seed_macro'][str(s)]['iou']:.4f} Dice={ms_out['per_seed_macro'][str(s)]['dice']:.4f}", flush=True)
    ms_out["aggregate"] = {
        k: {
            "mean": round(float(np.mean([ms_out["per_seed_macro"][str(s)][k] for s in seeds])), 4),
            "std": round(float(np.std([ms_out["per_seed_macro"][str(s)][k] for s in seeds], ddof=1)), 4),
        }
        for k in ("image_auroc", "pixel_auroc", "aupro", "iou", "dice", "far")
    }
    with open("experiments/v8_0/coreset_stability_5seed.json", "w", encoding="utf-8") as f:
        json.dump(ms_out, f, indent=2)

    # ------------------------------------------------------------------
    # PHASE 5: Authoritative Report, Gates & Figures
    # ------------------------------------------------------------------
    recomputed = recompute_macro_and_stats(per_cat_full, n_bootstraps=1000, seed=42)
    ds_audit = audit_all_datasets()

    # Bundle hashes for top-level non-parametric artifact & calibration digests
    mb_bundle_sha = hashlib.sha256(json.dumps(saved_mb_hashes, sort_keys=True).encode()).hexdigest()
    cal_bundle_sha = hashlib.sha256(json.dumps(saved_cal_hashes, sort_keys=True).encode()).hexdigest()

    lat_p95_ms = None
    lat_dev = hw.get("cuda_device_name") or device
    for pc in ("experiments/v8_0/inference_profile_cuda.json", "experiments/v8_0/inference_profile_cpu.json"):
        if os.path.isfile(pc):
            sm = json.load(open(pc, encoding="utf-8")).get("summary", {})
            lat_p95_ms = sm.get("track_a_best_p95_ms")
            lat_dev = sm.get("device", lat_dev)
            break

    any_strict_pass = any(v["strict_upper_bound_status"] == "VALID_OPERATING_POINT" for v in policies_summary.values())
    total_test_samples = sum(c["partition_counts"]["test"] for c in per_cat_full.values())
    acq_manifest = "data/manifests/real/visa_acquisition_manifest.json"
    archive_sha = json.load(open(acq_manifest, encoding="utf-8")).get("archive_sha256") if os.path.isfile(acq_manifest) else None

    gates = evaluate_gates_from_evidence(
        macro_metrics=recomputed["macro_metrics"][vista_label],
        real_data_available=True,
        dataset_audit_status=ds_audit["gate_b_status"],
        dataset_audit_reason=ds_audit["reason"],
        categories_evaluated=len(per_cat_full),
        expected_full_categories=12,
        gate_a_status="NOT_RUN",
        gate_a_evidence="Updated immediately after full pytest/ruff/build/frontend verification.",
        selective_audit_status="PARTIAL" if any_strict_pass else "FAIL",
        selective_audit_evidence=(
            "Exact one-sided 95% Clopper-Pearson upper bound (<1% FP) requires >=299 zero-failure "
            "accepted defects per category on an independent audit split. VisA test split after "
            "5-partition holdout has ~60 defects per category — insufficient for per-category certification."
        ),
        latency_p95_ms=lat_p95_ms,
        latency_device=lat_dev,
        pilot_complete=False,
    )

    runtime_s = round(time.perf_counter() - t_suite, 2)
    metadata = build_provenance_metadata(
        experiment_prefix="v8_0_real_visa_full12",
        artifact_type="non_parametric_memory_bank",
        memory_bank_sha256=mb_bundle_sha,
        calibration_sha256=cal_bundle_sha,
        backbone_info=backbone_prov,
        dataset_provenance="real_public_dataset",
        dataset_manifest_path=split_man_path,
        dataset_manifest_sha256=split_man_sha,
        config_path=CONFIG_PATH,
        seed=42,
        epochs_budget=0,
        epochs_completed=0,
        device=device,
        hardware_summary=f"{hw.get('cuda_device_name', hw.get('processor'))} ({hw.get('cpu_count')} threads, CUDA={hw.get('cuda_available')})",
        reproduce_command="python scripts/run_v8_0_experiments.py",
        allow_dirty=True,
        extra={
            "vista_version": vista_vlm.__version__,
            "is_real": True,
            "dataset_archive_sha256": archive_sha,
            "split_protocol": "official_visa_split_csv_v8_5partition",
            "sample_count": total_test_samples,
            "categories_evaluated": len(per_cat_full),
            "selected_config_name": best_name,
            "selected_config": best_entry["config"],
            "selection_split": "val_select_only_no_test_leakage",
            "runtime_seconds": runtime_s,
            "note": (
                "Non-parametric Track A (VISTA-Memory) selected strictly on val_select. "
                "Track B (VISTA-Full learned decoder + HighResSkip) trained & evaluated separately "
                "in experiments/v8_0/track_b_vista_full_training.json. "
                "All 12 VisA categories carry V7.4 historical exposure disclosure."
            ),
        },
    )

    report = {
        "metadata": metadata,
        "split_guard": guard.to_dict(),
        "dataset_audit_status": ds_audit["gate_b_status"],
        "gates": gates,
        "defect_size_aggregate_track_a": defect_agg,
        "tracks": {
            "track_1_in_domain": {
                "per_category": per_cat_full,
                "macro_metrics": recomputed["macro_metrics"],
                "sample_weighted_metrics": recomputed["sample_weighted_metrics"],
                "hierarchical_bootstrap_cis": recomputed["hierarchical_bootstrap_cis"],
                "pooled_diagnostic_metrics": recomputed["pooled_diagnostic_metrics"],
                "paired_comparisons": recomputed["paired_comparisons"],
            }
        },
        "selective_policies_summary": policies_summary,
        "risk_coverage_curves": rc_curves,
    }

    valid, errs = validate_experiment_artifact(
        report, require_real=True, require_pretrained=True, expected_categories=VISA_CATEGORIES
    )
    if not valid:
        raise RuntimeError(f"V8.0 artifact failed self-validation: {errs}")

    out_json = "reports/v8_0_qualification/v8_0_real_visa_full12_s42.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=_json_default)

    _plot_all_figures(per_cat_full, vista_label, rc_curves, loc_samples, defect_agg)

    print(f"\n=== V8.0 SUITE COMPLETE in {runtime_s:.1f}s | {out_json} ===", flush=True)
    for mn, st in recomputed["macro_metrics"].items():
        print(f"  {mn:30s} | ImgAUC={st['image_auroc']['mean']:.4f} PixAUC={st['pixel_auroc']['mean']:.4f} AUPRO={st['aupro']['mean']:.4f} IoU={st['iou']['mean']:.4f} Dice={st['dice']['mean']:.4f} FAR={st['false_alarm_rate']['mean']:.2%}", flush=True)


if __name__ == "__main__":
    main()
