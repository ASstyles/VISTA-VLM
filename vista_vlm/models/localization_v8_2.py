"""
VISTA-VLM V8.2 Tiny-Defect Localization & Adaptive ROI 2.0 Module.
=================================================================
Directly addresses the core V8.1 bottleneck:
  - Pixel AUROC was 0.9866 and AUPRO was 0.9536, YET IoU was 0.3569 and
    Tiny-defect IoU (<0.1% area) was only 0.0259!
  - Root cause: 14px DINOv2 ViT-S/14 patch stride + sigma=2.5 Gaussian blur
    + single global threshold dilates tiny defects into ~30x30px blobs
    (a 5x5px pinhole inside a 30x30px blob has IoU = 25/900 = 0.0278!).
  - V8.2 Remedies:
      1. Fast edge-preserving Guided Filter (He et al., 2013) snapping
         anomaly contours to high-res RGB/luminance edges.
      2. Half-patch shifted 2x2 multi-grid extraction (effective stride-7
         instead of stride-14!) aligned back into canonical image coordinates.
      3. Multi-layer distance weighting (block 4 fine edges vs 8/12 semantics).
      4. Local Z-score background suppression for faint low-contrast anomalies.
      5. Peak-relative adaptive contour & hysteresis thresholding.
      6. `AdaptiveROIRefinerV2`: batched GPU ROI inference, IoU duplicate
         suppression, uncertainty-gated ROI expansion, affine score alignment
         between global & zoomed crops, and zero-overhead early exit.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def _box_filter(img: np.ndarray, radius: int) -> np.ndarray:
    k = max(1, int(radius) * 2 + 1)
    return cv2.boxFilter(img.astype(np.float32), -1, (k, k), normalize=True, borderType=cv2.BORDER_REFLECT)


def guided_filter_map(
    guide_rgb_or_gray: np.ndarray,
    src_map: np.ndarray,
    *,
    radius: int = 6,
    eps: float = 0.01,
) -> np.ndarray:
    """
    Fast O(N) edge-preserving Guided Filter (He, Sun & Tang, TPAMI 2013).
    Snaps coarse anomaly heatmaps to exact physical edges of the high-resolution image.
    Args:
        guide_rgb_or_gray: HxW or HxWx3 image in [0, 1] or uint8 [0, 255].
        src_map: HxW anomaly heatmap (float32).
        radius: Local window radius in pixels.
        eps: Regularization controlling edge snapping strength (smaller = sharper).
    """
    p = src_map.astype(np.float32)
    g = guide_rgb_or_gray.astype(np.float32)
    if g.max() > 1.5:
        g = g / 255.0
    if g.ndim == 3:
        g = 0.299 * g[..., 0] + 0.587 * g[..., 1] + 0.114 * g[..., 2]
    if g.shape != p.shape:
        g = cv2.resize(g, (p.shape[1], p.shape[0]), interpolation=cv2.INTER_LINEAR)

    # Normalize src softly for stable variance scaling, then restore range
    p_min, p_max = float(p.min()), float(p.max())
    p_span = max(1e-6, p_max - p_min)
    pn = (p - p_min) / p_span

    mean_g = _box_filter(g, radius)
    mean_p = _box_filter(pn, radius)
    mean_gp = _box_filter(g * pn, radius)
    cov_gp = mean_gp - mean_g * mean_p
    mean_gg = _box_filter(g * g, radius)
    var_g = np.maximum(0.0, mean_gg - mean_g * mean_g)

    a = cov_gp / (var_g + float(eps))
    b = mean_p - a * mean_g

    mean_a = _box_filter(a, radius)
    mean_b = _box_filter(b, radius)
    q = mean_a * g + mean_b
    q = np.clip(q, 0.0, 1.0) * p_span + p_min
    return q.astype(np.float32)


def joint_bilateral_refine(
    amap: np.ndarray,
    *,
    sigma_color: float = 0.10,
    sigma_space: int = 5,
) -> np.ndarray:
    """Edge-preserving bilateral smoothing preventing tiny defect halo bleeding."""
    vmin, vmax = float(amap.min()), float(amap.max())
    if vmax <= vmin + 1e-6:
        return amap.astype(np.float32, copy=True)
    norm = np.clip((amap - vmin) / (vmax - vmin), 0.0, 1.0).astype(np.float32)
    sc = float(max(0.01, sigma_color))
    filt = cv2.bilateralFilter(norm, d=5, sigmaColor=sc, sigmaSpace=float(sigma_space))
    return (filt * (vmax - vmin) + vmin).astype(np.float32)


def local_contrast_suppress(
    amap: np.ndarray,
    *,
    bg_sigma: float = 21.0,
    alpha: float = 0.35,
) -> np.ndarray:
    """
    Suppresses smooth global illumination/background baseline drift while preserving
    compact local peaks (scratches, pinholes, small chips).
    """
    a = amap.astype(np.float32)
    bg = cv2.GaussianBlur(a, (0, 0), sigmaX=bg_sigma, sigmaY=bg_sigma)
    out = a - float(alpha) * np.maximum(0.0, bg - float(np.median(a)))
    return np.maximum(out, 0.0).astype(np.float32)


def peak_relative_hysteresis_mask(
    amap: np.ndarray,
    *,
    base_threshold: float,
    peak_ratio: float = 0.45,
    low_ratio: float = 0.75,
    min_comp_area: int = 0,
) -> np.ndarray:
    """
    Peak-relative hysteresis segmentation:
      - High threshold adapts per connected peak so bright tiny defects don't
        accumulate wide blurred halos (major cause of tiny-defect IoU ~0.026).
      - Low threshold preserves hairline crack connectivity attached to a strong seed.
    """
    a = amap.astype(np.float32)
    vmax = float(a.max())
    if vmax < base_threshold:
        return np.zeros_like(a, dtype=np.uint8)

    hi_thr = max(base_threshold, vmax * float(peak_ratio))
    lo_thr = max(base_threshold * float(low_ratio), base_threshold)

    seeds = (a >= hi_thr).astype(np.uint8)
    support = (a >= lo_thr).astype(np.uint8)
    if seeds.sum() == 0:
        return (a >= base_threshold).astype(np.uint8)

    # Keep only support components that intersect at least one strong seed
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(support, connectivity=8)
    out = np.zeros_like(a, dtype=np.uint8)
    for lbl in range(1, n_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if min_comp_area > 0 and area < min_comp_area:
            continue
        comp = labels == lbl
        if np.any(seeds[comp]):
            out[comp] = 1
    return out


def compute_weighted_multilayer_distance(
    patch_features: Sequence[torch.Tensor],
    mem: torch.Tensor,
    mem_nsq: torch.Tensor,
    *,
    layer_weights: Sequence[float] = (1.0, 1.0, 1.0),
    k_neighbors: int = 3,
    agg: str = "mean",
    out_size: int = 518,
    smooth_sigma: float = 1.5,
) -> np.ndarray:
    """
    Weighted multi-layer L2-normalized GEMM k-NN anomaly distance map.
    Allows emphasizing fine structural DINOv2 Block 4 for tiny-defect boundaries
    without retraining or rebuilding the underlying memory bank!
    """
    assert len(patch_features) == len(layer_weights), "layer_weights must match patch_features count"
    dt = mem.dtype
    device = mem.device

    norm_w = [float(w) for w in layer_weights]
    # Scale each block by sqrt(w) so squared Euclidean distance equals weighted sum
    # Normalize weights to preserve overall distance scale
    w_mean = max(1e-6, sum(norm_w) / len(norm_w))
    scaled = []
    for p, w in zip(patch_features, norm_w):
        pf = F.normalize(p.float(), p=2.0, dim=1) * (float(np.sqrt(max(0.0, w / w_mean))))
        scaled.append(pf)
    cat = torch.cat(scaled, dim=1)
    _, C, gh, gw = cat.shape
    q = cat[0].permute(1, 2, 0).reshape(gh * gw, C).to(device=device, dtype=dt)
    d_sq = (q ** 2).sum(dim=1, keepdim=True) + mem_nsq.unsqueeze(0) - 2.0 * (q @ mem.T)
    d = torch.sqrt(torch.clamp(d_sq.float(), min=0.0))
    if agg == "1nn" or k_neighbors <= 1:
        ps = d.min(dim=1).values
    else:
        tk = torch.topk(d, k=min(k_neighbors, mem.shape[0]), dim=1, largest=False).values
        ps = tk.mean(dim=1)
    amap = F.interpolate(ps.reshape(1, 1, gh, gw), size=(out_size, out_size), mode="bilinear", align_corners=False)
    out = amap.squeeze().cpu().numpy().astype(np.float32)
    if smooth_sigma > 0.0:
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=smooth_sigma, sigmaY=smooth_sigma)
    return out


@torch.inference_mode()
def score_shifted_grid_stride7(
    x: torch.Tensor,
    score_batch_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    shifts: Sequence[Tuple[int, int]] = ((0, 0), (7, 0), (0, 7), (7, 7)),
    patch_size: int = 14,
) -> np.ndarray:
    """
    Half-patch shifted multi-grid DINOv2 extraction (effective stride 7px instead of 14px!).
    Stacks all shifted views into ONE GPU batch for maximum RTX 2050 / cloud throughput,
    aligns each resulting map back to original pixel coordinates, and averages.
    """
    _, _, H, W = x.shape
    pad = patch_size // 2
    x_pad = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    views = []
    for dy, dx in shifts:
        # Take HxW view offset by (dy, dx) inside padded canvas
        sy = pad - dy
        sx = pad - dx
        views.append(x_pad[:, :, sy:sy + H, sx:sx + W])
    batch = torch.cat(views, dim=0)  # [S, C, H, W]
    maps_b = score_batch_fn(batch)   # [S, 1, H, W] or [S, H, W]
    if maps_b.ndim == 4:
        maps_b = maps_b.squeeze(1)
    acc = np.zeros((H, W), dtype=np.float32)
    cnt = np.zeros((H, W), dtype=np.float32)
    maps_np = maps_b.float().cpu().numpy()
    for i, (dy, dx) in enumerate(shifts):
        m = maps_np[i]
        # Shift back: view pixel (y, x) corresponds to canvas (pad-dy+y, pad-dx+x) = orig (y-dy, x-dx)
        y0_src = max(0, dy)
        y1_src = min(H, H + dy)
        x0_src = max(0, dx)
        x1_src = min(W, W + dx)
        y0_dst = max(0, -dy)
        y1_dst = min(H, H - dy)
        x0_dst = max(0, -dx)
        x1_dst = min(W, W - dx)
        acc[y0_dst:y1_dst, x0_dst:x1_dst] += m[y0_src:y1_src, x0_src:x1_src]
        cnt[y0_dst:y1_dst, x0_dst:x1_dst] += 1.0
    return acc / np.maximum(cnt, 1.0)


def _box_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ay0, ay1, ax0, ax1 = a
    by0, by1, bx0, bx1 = b
    iy0, iy1 = max(ay0, by0), min(ay1, by1)
    ix0, ix1 = max(ax0, bx0), min(ax1, bx1)
    inter = max(0, iy1 - iy0) * max(0, ix1 - ix0)
    if inter == 0:
        return 0.0
    aa = max(1, (ay1 - ay0) * (ax1 - ax0))
    ba = max(1, (by1 - by0) * (bx1 - bx0))
    return float(inter) / float(aa + ba - inter)


class AdaptiveROIRefinerV2:
    """
    V8.2 Adaptive ROI 2.0:
      - Fast early exit when global peak < `trigger_threshold`
      - Peak + local-variance suspicious region proposal
      - Duplicate-ROI IoU suppression (`iou_suppress_thr`)
      - Uncertainty-guided crop size expansion for borderline peaks
      - Batched GPU scoring (`score_batch_fn`) cutting multi-ROI overhead dramatically
      - Optional affine median/MAD score alignment between zoomed crop & global window
        so zooming does NOT shift false-alarm baseline!
      - Smooth Gaussian feather fusion
    """
    def __init__(
        self,
        *,
        trigger_threshold: float = 0.35,
        roi_size_frac: float = 0.45,
        max_rois: int = 2,
        blend_weight: float = 0.65,
        iou_suppress_thr: float = 0.30,
        align_scores: bool = True,
        min_box_px: int = 96,
        uncertainty_expand: float = 1.15,
    ):
        self.trigger_threshold = float(trigger_threshold)
        self.roi_size_frac = float(np.clip(roi_size_frac, 0.25, 0.75))
        self.max_rois = max(1, int(max_rois))
        self.blend_weight = float(np.clip(blend_weight, 0.0, 1.0))
        self.iou_suppress_thr = float(iou_suppress_thr)
        self.align_scores = bool(align_scores)
        self.min_box_px = int(min_box_px)
        self.uncertainty_expand = float(uncertainty_expand)

    @staticmethod
    def _gaussian_window(h: int, w: int) -> np.ndarray:
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)
        win = np.outer(np.exp(-2.5 * yy ** 2), np.exp(-2.5 * xx ** 2))
        return win / max(1e-6, float(win.max()))

    def propose_rois(self, global_map: np.ndarray) -> List[Tuple[int, int, int, int]]:
        H, W = global_map.shape[:2]
        gmax = float(global_map.max())
        if gmax < self.trigger_threshold:
            return []

        work = global_map.astype(np.float32, copy=True)
        # Mildly boost sharp isolated peaks (tiny defects) via local Laplacian contrast
        local_bg = cv2.GaussianBlur(work, (0, 0), sigmaX=11.0, sigmaY=11.0)
        salience = work + 0.15 * np.maximum(0.0, work - local_bg)

        rois: List[Tuple[int, int, int, int]] = []
        base_h = max(self.min_box_px, int(round(H * self.roi_size_frac)))
        base_w = max(self.min_box_px, int(round(W * self.roi_size_frac)))

        for _ in range(self.max_rois * 3):
            if len(rois) >= self.max_rois:
                break
            idx = int(np.argmax(salience))
            py, px = divmod(idx, W)
            peak_val = float(work[py, px])
            if peak_val < self.trigger_threshold:
                break
            # Borderline uncertainty expands crop slightly to capture wider defect context
            is_borderline = peak_val < (self.trigger_threshold * 1.15)
            mult = self.uncertainty_expand if is_borderline else 1.0
            bh = min(H, max(self.min_box_px, int(round(base_h * mult))))
            bw = min(W, max(self.min_box_px, int(round(base_w * mult))))
            y0 = max(0, min(H - bh, py - bh // 2))
            x0 = max(0, min(W - bw, px - bw // 2))
            box = (y0, y0 + bh, x0, x0 + bw)
            # Mask out peak neighborhood regardless so loop always advances
            my0, my1 = max(0, py - bh // 3), min(H, py + bh // 3)
            mx0, mx1 = max(0, px - bw // 3), min(W, px + bw // 3)
            salience[my0:my1, mx0:mx1] = -1.0
            if any(_box_iou(box, prev) > self.iou_suppress_thr for prev in rois):
                continue
            rois.append(box)
        return rois

    def align_roi_map(self, global_patch: np.ndarray, roi_map: np.ndarray) -> np.ndarray:
        """
        Aligns zoomed ROI median/background to the corresponding global patch so zoom
        scale shift does not inflate false alarms while preserving sharp defect peaks.
        """
        if not self.align_scores:
            return roi_map
        g_med = float(np.median(global_patch))
        r_med = float(np.median(roi_map))
        aligned = roi_map - (r_med - g_med)
        return np.maximum(aligned, 0.0).astype(np.float32)

    def refine_tensor_batched(
        self,
        x: torch.Tensor,
        global_map: np.ndarray,
        score_batch_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        out_size: int = 518,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Runs ALL proposed ROI crops in a SINGLE batched GPU forward pass and fuses
        them back with Gaussian feathering + median baseline alignment.
        """
        rois = self.propose_rois(global_map)
        if not rois:
            return global_map, {"roi_triggered": False, "num_rois": 0, "boxes": []}
        crops = []
        for (y0, y1, x0, x1) in rois:
            crop = F.interpolate(
                x[:, :, y0:y1, x0:x1],
                size=(out_size, out_size),
                mode="bilinear",
                align_corners=False,
            )
            crops.append(crop)
        batch = torch.cat(crops, dim=0)
        rmaps_t = score_batch_fn(batch)
        if rmaps_t.ndim == 4:
            rmaps_t = rmaps_t.squeeze(1)
        rmaps_np = rmaps_t.float().cpu().numpy()

        out = global_map.astype(np.float32, copy=True)
        for idx, (y0, y1, x0, x1) in enumerate(rois):
            h, w = y1 - y0, x1 - x0
            resized = cv2.resize(rmaps_np[idx].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            aligned = self.align_roi_map(global_map[y0:y1, x0:x1], resized)
            win = self._gaussian_window(h, w) * self.blend_weight
            out[y0:y1, x0:x1] = (1.0 - win) * out[y0:y1, x0:x1] + win * aligned
        return out, {
            "roi_triggered": True,
            "num_rois": len(rois),
            "boxes": [list(b) for b in rois],
        }
