"""
VISTA-VLM V8.0 Three-Track Model Architecture.
==============================================
Separates VISTA-VLM into three cleanly identifiable, independently configured,
serialized, and evaluated model tracks:

  TRACK A — VISTA-Memory (`VISTAMemoryDetector`)
      Non-parametric industrial anomaly detector using official pretrained DINOv2
      multi-layer patch features, L2 normalization, coreset memory bank, fast
      GEMM nearest-neighbor search, optional overlapping multi-scale tiling for
      tiny defects, local anomaly scoring, boundary refinement, and conformal calibration.

  TRACK B — VISTA-Full (`VISTAFullDetector`)
      Complete learned anomaly architecture combining frozen (or partially fine-tuned)
      pretrained DINOv2 features, multi-scale global-local FiLM fusion, optional
      high-resolution RGB convolutional skip branch (for sub-patch defects <14x14 px),
      progressive SE-attention segmentation decoder, learnable residual memory gate,
      trainable image-level classification head, defect-region extraction, and
      epistemic uncertainty estimation (neural/memory disagreement + MC dropout).

  TRACK C — VISTA-Verify (`VISTAVerifySubsystem`)
      Optional vision-language verification subsystem using official SHA-256-verified
      pretrained CLIP ViT-B/16 with multi-template prompt ensembles, validation-only
      prompt selection, paraphrase robustness auditing, ROI-based verification, and
      strict advisory-only semantics (detector functions cleanly if CLIP is absent).
"""

from __future__ import annotations

import hashlib
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from vista_vlm.models.backbones.clip_vision import PretrainedCLIPWeightsError
from vista_vlm.models.backbones.dinov2 import dinov2_vits14
from vista_vlm.models.language_verifier import LanguageVerifier
from vista_vlm.models.memory_bank import coreset_approx_greedy_k_center
from vista_vlm.models.vista_model import VISTAAnomalyModel
from vista_vlm.data.splits import validate_split_usage
from vista_vlm.utils.logger import setup_logger

logger = setup_logger("vista_vlm.tracks")


# ---------------------------------------------------------------------------
# High-Resolution RGB Skip Encoder (Solves DINOv2 14x14 patch-grid bottleneck)
# ---------------------------------------------------------------------------

class HighResRGBSkipEncoder(nn.Module):
    """
    Lightweight 3-stage convolutional encoder extracting fine-resolution edge/texture
    skip features directly from the RGB image (at H/2 and H/4 resolution) so defects
    smaller than DINOv2's 14x14 patch stride are preserved in Track B (VISTA-Full).
    """
    def __init__(self, in_chans: int = 3, c_half: int = 16, c_quarter: int = 32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_chans, c_half, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(8, c_half), num_channels=c_half),
            nn.GELU(),
            nn.Conv2d(c_half, c_half, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(8, c_half), num_channels=c_half),
            nn.GELU(),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(c_half, c_quarter, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(8, c_quarter), num_channels=c_quarter),
            nn.GELU(),
            nn.Conv2d(c_quarter, c_quarter, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(8, c_quarter), num_channels=c_quarter),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f_half = self.stem(x)       # [B, 16, H/2, W/2]
        f_quarter = self.stage2(f_half)  # [B, 32, H/4, W/4]
        return f_half, f_quarter


# ---------------------------------------------------------------------------
# Defect Region Extraction & Morphological Refinement Utilities
# ---------------------------------------------------------------------------

def refine_anomaly_map(
    amap: np.ndarray,
    *,
    smooth_sigma: float = 0.0,
    bilateral_filter: bool = False,
    percentile_clip: Optional[float] = None,
) -> np.ndarray:
    """Applies configurable spatial smoothing / edge-preserving bilateral filtering."""
    out = amap.astype(np.float32, copy=True)
    if smooth_sigma > 0.0:
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=smooth_sigma, sigmaY=smooth_sigma)
    if bilateral_filter:
        vmin, vmax = float(out.min()), float(out.max())
        if vmax > vmin:
            u8 = np.clip((out - vmin) / (vmax - vmin) * 255.0, 0, 255).astype(np.uint8)
            filt = cv2.bilateralFilter(u8, d=5, sigmaColor=35, sigmaSpace=5)
            out = (filt.astype(np.float32) / 255.0) * (vmax - vmin) + vmin
    if percentile_clip is not None:
        hi = float(np.percentile(out, percentile_clip))
        out = np.clip(out, 0.0, max(1e-6, hi))
    return out


def refine_binary_mask(
    mask_bin: np.ndarray,
    *,
    min_component_area: int = 0,
    morph_open_ksize: int = 0,
    morph_close_ksize: int = 0,
) -> np.ndarray:
    """Connected-component and morphological cleanup for segmentation masks."""
    out = (mask_bin > 0).astype(np.uint8)
    if morph_open_ksize >= 3:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_open_ksize, morph_open_ksize))
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, k)
    if morph_close_ksize >= 3:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_close_ksize, morph_close_ksize))
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k)
    if min_component_area > 0:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(out, connectivity=8)
        cleaned = np.zeros_like(out)
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= min_component_area:
                cleaned[labels == lbl] = 1
        out = cleaned
    return out


def extract_defect_regions(
    anomaly_map: np.ndarray,
    threshold: float,
    *,
    min_area: int = 4,
) -> List[Dict[str, Any]]:
    """Extracts connected anomalous defect regions with bounding boxes, area, and peak/mean scores."""
    binary = (anomaly_map > threshold).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    H, W = anomaly_map.shape[:2]
    total_px = float(max(1, H * W))
    regions: List[Dict[str, Any]] = []
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        w = int(stats[lbl, cv2.CC_STAT_WIDTH])
        h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        comp = labels == lbl
        vals = anomaly_map[comp]
        ratio = area / total_px
        size_bucket = (
            "tiny (<0.1%)" if ratio < 0.001
            else "small (0.1-1%)" if ratio < 0.01
            else "medium (1-5%)" if ratio < 0.05
            else "large (>5%)"
        )
        regions.append({
            "box": [x, y, x + w, y + h],
            "area_px": area,
            "area_fraction": round(ratio, 6),
            "size_bucket": size_bucket,
            "mean_score": round(float(vals.mean()), 4),
            "max_score": round(float(vals.max()), 4),
        })
    regions.sort(key=lambda r: r["max_score"], reverse=True)
    return regions


# ---------------------------------------------------------------------------
# TRACK A — VISTA-Memory (Non-Parametric DINOv2 + Multi-Scale Memory Bank)
# ---------------------------------------------------------------------------

class VISTAMemoryDetector:
    """
    TRACK A: High-quality non-parametric industrial anomaly detector.
    Supports single-scale, multi-layer feature concat, L2 normalization,
    coreset compression, fast GEMM k-NN search, overlapping 2x2 high-res tiling,
    and SHA-256-verified memory-bank persistence.
    """
    TRACK_ID = "VISTA-Memory"
    ARTIFACT_TYPE = "non_parametric_memory_bank"

    def __init__(
        self,
        *,
        image_size: int = 518,
        layers: Sequence[int] = (4, 8, 12),
        coreset_max_patches: int = 4000,
        k_neighbors: int = 1,
        neighbor_agg: str = "1nn",
        smooth_sigma: float = 2.0,
        score_mode: str = "max",
        local_tile_weight: float = 0.0,
        device: str = "auto",
        pretrained: bool = True,
        offline_only: bool = True,
        attn_implementation: str = "sdpa",
        encoder: Optional[nn.Module] = None,
        use_fp16: bool = True,
    ):
        self.image_size = int(image_size)
        self.layers = tuple(layers)
        self.coreset_max_patches = int(coreset_max_patches)
        self.k_neighbors = max(1, int(k_neighbors))
        self.neighbor_agg = neighbor_agg
        self.smooth_sigma = float(smooth_sigma)
        self.score_mode = score_mode
        self.local_tile_weight = float(local_tile_weight)
        self.use_fp16 = bool(use_fp16)

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        if encoder is not None:
            self.encoder = encoder.to(self.device).eval()
        else:
            self.encoder = dinov2_vits14(
                img_size=self.image_size,
                out_indices=list(self.layers),
                pretrained=pretrained,
                offline_only=offline_only,
                attn_implementation=attn_implementation,
            ).to(self.device).eval()

        self.memory_bank: Optional[torch.Tensor] = None
        self.mem_norm_sq: Optional[torch.Tensor] = None
        self.category: Optional[str] = None
        self.sha256: Optional[str] = None
        self.ref_stats: Dict[str, float] = {}

    def get_provenance(self) -> Dict[str, Any]:
        bb = self.encoder.get_provenance() if hasattr(self.encoder, "get_provenance") else {}
        return {
            "track_id": self.TRACK_ID,
            "artifact_type": self.ARTIFACT_TYPE,
            "layers": list(self.layers),
            "coreset_max_patches": self.coreset_max_patches,
            "k_neighbors": self.k_neighbors,
            "neighbor_agg": self.neighbor_agg,
            "smooth_sigma": self.smooth_sigma,
            "score_mode": self.score_mode,
            "local_tile_weight": self.local_tile_weight,
            "memory_bank_sha256": self.sha256,
            "category": self.category,
            "backbone": bb,
        }

    @torch.inference_mode()
    def extract_patches(self, x: torch.Tensor) -> torch.Tensor:
        """Extracts concatenated L2-normalized multi-layer patch tensor [B, C_sum, gh, gw]."""
        x = x.to(self.device)
        if self.use_fp16 and self.device.startswith("cuda"):
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = self.encoder(x)
        else:
            out = self.encoder(x)
        feats = [F.normalize(p.float(), p=2.0, dim=1) for p in out["patch_features"]]
        return torch.cat(feats, dim=1)

    @torch.inference_mode()
    def extract_tiled_patches(self, x: torch.Tensor, overlap: float = 0.25) -> List[Tuple[torch.Tensor, Tuple[int, int, int, int]]]:
        """
        Extracts 2x2 overlapping high-resolution tiles resized to image_size for
        tiny-defect sensitivity. Returns list of (patch_tensor, (y0, y1, x0, x1)).
        """
        _, _, H, W = x.shape
        th = int(round(H * (0.5 + overlap * 0.5)))
        tw = int(round(W * (0.5 + overlap * 0.5)))
        coords = [
            (0, th, 0, tw),
            (0, th, W - tw, W),
            (H - th, H, 0, tw),
            (H - th, H, W - tw, W),
        ]
        results = []
        for y0, y1, x0, x1 in coords:
            crop = x[:, :, y0:y1, x0:x1]
            crop_r = F.interpolate(crop, size=(self.image_size, self.image_size), mode="bicubic", align_corners=False)
            results.append((self.extract_patches(crop_r), (y0, y1, x0, x1)))
        return results

    def fit_from_patch_tensors(
        self,
        train_patches: torch.Tensor,
        *,
        category: str = "generic",
        seed: int = 42,
        subsample_before_coreset: int = 25000,
    ) -> Dict[str, Any]:
        """Fits approximate greedy k-center coreset memory bank from [N, C, H, W] patches."""
        N, C, H, W = train_patches.shape
        flat = train_patches.permute(0, 2, 3, 1).reshape(-1, C).float().cpu()
        if flat.shape[0] > subsample_before_coreset:
            g = torch.Generator().manual_seed(seed)
            perm = torch.randperm(flat.shape[0], generator=g)[:subsample_before_coreset]
            flat = flat[perm]
        n_target = min(self.coreset_max_patches, flat.shape[0])
        cs, _ = coreset_approx_greedy_k_center(flat, n_target, proj_dim=64, seed=seed)
        self.memory_bank = cs.to(device=self.device, dtype=torch.float32)
        self.mem_norm_sq = (self.memory_bank ** 2).sum(dim=1)
        self.category = category
        self.sha256 = hashlib.sha256(self.memory_bank.cpu().numpy().tobytes()).hexdigest()

        # Estimate reference distance distribution on subset
        sub = flat[: min(2000, flat.shape[0])].to(self.device)
        d = self._gemm_knn(sub)
        arr = d.cpu().numpy()
        self.ref_stats = {
            "min": round(float(np.min(arr)), 5),
            "median": round(float(np.median(arr)), 5),
            "p95": round(float(np.percentile(arr, 95)), 5),
            "p99": round(float(np.percentile(arr, 99)), 5),
            "max": round(float(np.max(arr)), 5),
        }
        return {
            "category": category,
            "coreset_size": int(self.memory_bank.shape[0]),
            "feature_dim": int(self.memory_bank.shape[1]),
            "sha256": self.sha256,
            "ref_stats": self.ref_stats,
        }

    def _gemm_knn(self, q_flat: torch.Tensor) -> torch.Tensor:
        """Fast GPU/CPU GEMM k-NN Euclidean distance."""
        assert self.memory_bank is not None and self.mem_norm_sq is not None
        q = q_flat.to(device=self.device, dtype=torch.float32)
        q_norm_sq = (q ** 2).sum(dim=1, keepdim=True)
        d_sq = torch.clamp(q_norm_sq + self.mem_norm_sq.unsqueeze(0) - 2.0 * (q @ self.memory_bank.T), min=0.0)
        d = torch.sqrt(d_sq)
        k_eff = min(self.k_neighbors, self.memory_bank.shape[0])
        if self.neighbor_agg == "1nn" or k_eff == 1:
            return d.min(dim=1).values
        topk, _ = torch.topk(d, k=k_eff, dim=1, largest=False)
        if self.neighbor_agg == "mean":
            return topk.mean(dim=1)
        w = F.softmax(-topk * 2.0, dim=1)
        return (topk * w).sum(dim=1)

    @torch.inference_mode()
    def score_patches(
        self,
        query_patches: torch.Tensor,
        *,
        out_size: Optional[Tuple[int, int]] = None,
        smooth_sigma: Optional[float] = None,
    ) -> np.ndarray:
        """Computes anomaly maps [N, H, W] from patch tensor [N, C, gh, gw]."""
        N, C, gh, gw = query_patches.shape
        target = out_size or (self.image_size, self.image_size)
        sigma = self.smooth_sigma if smooth_sigma is None else float(smooth_sigma)
        maps = np.empty((N, target[0], target[1]), dtype=np.float32)
        for i in range(N):
            q = query_patches[i].permute(1, 2, 0).reshape(gh * gw, C)
            p_scores = self._gemm_knn(q).reshape(1, 1, gh, gw)
            up = F.interpolate(p_scores, size=target, mode="bilinear", align_corners=False)
            m = up.squeeze().cpu().numpy()
            maps[i] = refine_anomaly_map(m, smooth_sigma=sigma) if sigma > 0 else m
        return maps

    def aggregate_image_scores(self, maps: np.ndarray, mode: Optional[str] = None) -> np.ndarray:
        m_mode = mode or self.score_mode
        N = maps.shape[0]
        flat = maps.reshape(N, -1)
        if m_mode == "max":
            return flat.max(axis=1)
        if m_mode == "top_0.5pct":
            k = max(1, int(flat.shape[1] * 0.005))
            return np.sort(flat, axis=1)[:, -k:].mean(axis=1)
        if m_mode == "top_1pct":
            k = max(1, int(flat.shape[1] * 0.01))
            return np.sort(flat, axis=1)[:, -k:].mean(axis=1)
        if m_mode == "top_9_patches":
            k = max(1, int(flat.shape[1] * (9.0 / 1369.0)))
            return np.sort(flat, axis=1)[:, -k:].mean(axis=1)
        if m_mode == "max_plus_mean":
            return 0.85 * flat.max(axis=1) + 0.15 * flat.mean(axis=1)
        return flat.max(axis=1)

    def save_artifact(self, path: str) -> str:
        """Saves non-parametric memory-bank artifact atomically and returns SHA-256."""
        if self.memory_bank is None:
            raise RuntimeError("Cannot save unfitted VISTA-Memory bank.")
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload = {
            "track_id": self.TRACK_ID,
            "artifact_type": self.ARTIFACT_TYPE,
            "category": self.category,
            "layers": list(self.layers),
            "coreset_max_patches": self.coreset_max_patches,
            "k_neighbors": self.k_neighbors,
            "neighbor_agg": self.neighbor_agg,
            "smooth_sigma": self.smooth_sigma,
            "score_mode": self.score_mode,
            "ref_stats": self.ref_stats,
            "tensor_sha256": self.sha256,
            "memory_bank": self.memory_bank.cpu(),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        tmp = f"{path}.tmp"
        torch.save(payload, tmp)
        os.replace(tmp, path)
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
        return h.hexdigest()

    def load_artifact(self, path: str) -> Dict[str, Any]:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        mem = payload["memory_bank"].to(device=self.device, dtype=torch.float32)
        actual_sha = hashlib.sha256(mem.cpu().numpy().tobytes()).hexdigest()
        if payload.get("tensor_sha256") and actual_sha != payload["tensor_sha256"]:
            raise ValueError(f"Memory bank SHA-256 mismatch in {path}")
        self.memory_bank = mem
        self.mem_norm_sq = (mem ** 2).sum(dim=1)
        self.category = payload.get("category")
        self.sha256 = actual_sha
        self.ref_stats = payload.get("ref_stats", {})
        self.layers = tuple(payload.get("layers", self.layers))
        self.k_neighbors = int(payload.get("k_neighbors", self.k_neighbors))
        self.neighbor_agg = str(payload.get("neighbor_agg", self.neighbor_agg))
        self.smooth_sigma = float(payload.get("smooth_sigma", self.smooth_sigma))
        self.score_mode = str(payload.get("score_mode", self.score_mode))
        return payload


# ---------------------------------------------------------------------------
# TRACK B — VISTA-Full (Complete Learned Architecture + High-Res RGB Skips)
# ---------------------------------------------------------------------------

class LoRALinear(nn.Module):
    """Lightweight Low-Rank Adaptation (LoRA) wrapper for parameter-efficient DINOv2 fine-tuning."""
    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = int(rank)
        self.scaling = float(alpha) / float(max(1, rank))
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=np.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scaling
        return base_out + lora_out


def inject_lora_into_dinov2(
    encoder: nn.Module,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    last_n_blocks: int = 4,
) -> int:
    """
    Freezes all DINOv2 weights and injects LoRA adapters into the attention Q/V
    projections of the last `last_n_blocks` transformer blocks.
    Supports both Transformers 4.x (`blk.attention.attention.{query,value}`) and
    Transformers 5.x (`blk.attention.{q_proj,v_proj}`).
    Returns count of trainable LoRA parameters.
    """
    for p in encoder.parameters():
        p.requires_grad = False
    inner = getattr(encoder, "model", None)
    layers = getattr(getattr(inner, "encoder", None), "layer", None)
    if layers is None:
        return 0
    injected_count = 0
    for blk in layers[max(0, len(layers) - last_n_blocks):]:
        attn = getattr(blk, "attention", None)
        if attn is None:
            continue
        # Transformers 4.x: nested .attention.{query,value}; Transformers 5.x: flat .{q_proj,v_proj}
        if hasattr(attn, "attention") and hasattr(attn.attention, "query"):
            qkv_parent, attrs = attn.attention, ("query", "value")
        elif hasattr(attn, "q_proj") and hasattr(attn, "v_proj"):
            qkv_parent, attrs = attn, ("q_proj", "v_proj")
        else:
            qkv_parent, attrs = attn, ("query", "value")
        for attr in attrs:
            lin = getattr(qkv_parent, attr, None)
            if isinstance(lin, nn.Linear):
                setattr(qkv_parent, attr, LoRALinear(lin, rank=rank, alpha=alpha).to(lin.weight.device, lin.weight.dtype))
                injected_count += 1
    if injected_count == 0:
        logger.warning("inject_lora_into_dinov2() matched 0 linear attention layers — verify Transformers version layout!")
    return sum(p.numel() for p in encoder.parameters() if p.requires_grad)


class CategoryConditioningFiLM(nn.Module):
    """Category-conditioned FiLM modulation enabling unified multi-category VISTA-Full."""
    def __init__(self, num_categories: int = 13, embed_dim: int = 32, channels: int = 16):
        super().__init__()
        self.num_categories = int(num_categories)
        self.embedding = nn.Embedding(num_categories, embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, channels * 2),
            nn.GELU(),
            nn.Linear(channels * 2, channels * 2),
        )
        # Identity initialization so training starts smoothly
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, feat: torch.Tensor, category_ids: torch.Tensor) -> torch.Tensor:
        ids = category_ids.clamp(0, self.num_categories - 1)
        emb = self.embedding(ids)
        gamma, beta = self.mlp(emb).chunk(2, dim=-1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return (1.0 + gamma) * feat + beta


class VISTATinyStudent(nn.Module):
    """
    Lightweight (~0.6M params) CNN student network for knowledge distillation from
    VISTA-Memory / VISTA-Full teacher soft anomaly maps and image scores.
    Designed for ultra-fast CPU / edge deployment.
    """
    def __init__(self, in_chans: int = 3, base_ch: int = 24):
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_chans, base_ch, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_ch), nn.GELU(),
            nn.Conv2d(base_ch, base_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch), nn.GELU(),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(base_ch, base_ch * 2, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_ch * 2), nn.GELU(),
            nn.Conv2d(base_ch * 2, base_ch * 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch * 2), nn.GELU(),
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(base_ch * 2, base_ch * 4, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_ch * 4), nn.GELU(),
            nn.Conv2d(base_ch * 4, base_ch * 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch * 4), nn.GELU(),
        )
        self.lat2 = nn.Conv2d(base_ch * 2, base_ch * 2, 1)
        self.lat1 = nn.Conv2d(base_ch, base_ch, 1)
        self.up32 = nn.Conv2d(base_ch * 4, base_ch * 2, 1)
        self.up21 = nn.Conv2d(base_ch * 2, base_ch, 1)
        self.seg_head = nn.Sequential(
            nn.Conv2d(base_ch, base_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch), nn.GELU(),
            nn.Conv2d(base_ch, 1, 1),
        )
        self.img_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(base_ch * 4, 1),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        H, W = x.shape[-2:]
        f1 = self.enc1(x)   # H/2
        f2 = self.enc2(f1)  # H/4
        f3 = self.enc3(f2)  # H/8
        d2 = F.interpolate(self.up32(f3), size=f2.shape[-2:], mode="bilinear", align_corners=False) + self.lat2(f2)
        d1 = F.interpolate(self.up21(d2), size=f1.shape[-2:], mode="bilinear", align_corners=False) + self.lat1(f1)
        logits = F.interpolate(self.seg_head(d1), size=(H, W), mode="bilinear", align_corners=False)
        amap = torch.sigmoid(logits)
        img_logit = self.img_head(f3).squeeze(-1)
        img_score = 0.5 * torch.sigmoid(img_logit) + 0.5 * amap.flatten(1).topk(max(1, (H * W) // 200), dim=1).values.mean(dim=1)
        return {"pixel_logits": logits, "anomaly_map": amap, "image_score": img_score, "image_logit": img_logit}


class AdaptiveROIRefiner:
    """
    Coarse-to-Fine Adaptive ROI Refinement (V8.1 Tiny-Defect Breakthrough).
    Runs fast global 518x518 scoring first; ONLY when the global peak exceeds
    `trigger_threshold` (chosen strictly on `val_select`), extracts top-K
    high-resolution zoom windows, scores them with the detector at full 518x518
    (2x-2.5x effective patch resolution), and Gaussian-feathers them back into
    global image coordinates.
    """
    def __init__(
        self,
        *,
        trigger_threshold: float = 0.35,
        roi_size_frac: float = 0.45,
        max_rois: int = 2,
        blend_weight: float = 0.60,
    ):
        self.trigger_threshold = float(trigger_threshold)
        self.roi_size_frac = float(np.clip(roi_size_frac, 0.25, 0.75))
        self.max_rois = max(1, int(max_rois))
        self.blend_weight = float(np.clip(blend_weight, 0.0, 1.0))

    @staticmethod
    def _gaussian_window(h: int, w: int) -> np.ndarray:
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)
        wy = np.exp(-2.5 * yy ** 2)
        wx = np.exp(-2.5 * xx ** 2)
        win = np.outer(wy, wx)
        return win / max(1e-6, float(win.max()))

    def propose_rois(self, global_map: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Proposes non-overlapping square ROI windows around peak anomaly responses."""
        H, W = global_map.shape[:2]
        if float(global_map.max()) < self.trigger_threshold:
            return []
        box_h = max(64, int(round(H * self.roi_size_frac)))
        box_w = max(64, int(round(W * self.roi_size_frac)))
        work = global_map.copy()
        rois: List[Tuple[int, int, int, int]] = []
        for _ in range(self.max_rois):
            idx = int(np.argmax(work))
            py, px = divmod(idx, W)
            peak_val = float(work[py, px])
            if peak_val < self.trigger_threshold:
                break
            y0 = max(0, min(H - box_h, py - box_h // 2))
            x0 = max(0, min(W - box_w, px - box_w // 2))
            y1 = y0 + box_h
            x1 = x0 + box_w
            rois.append((y0, y1, x0, x1))
            # Suppress selected neighborhood so next ROI covers a distinct region
            work[y0:y1, x0:x1] = -1.0
        return rois

    def fuse(
        self,
        global_map: np.ndarray,
        roi_results: List[Tuple[Tuple[int, int, int, int], np.ndarray]],
    ) -> np.ndarray:
        """Blends zoomed ROI anomaly maps into the global map with smooth Gaussian feathering."""
        if not roi_results:
            return global_map
        out = global_map.astype(np.float32, copy=True)
        for (y0, y1, x0, x1), rmap in roi_results:
            h, w = y1 - y0, x1 - x0
            resized = cv2.resize(rmap.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            win = self._gaussian_window(h, w) * self.blend_weight
            out[y0:y1, x0:x1] = (1.0 - win) * out[y0:y1, x0:x1] + win * resized
        return out


class VISTAFullDetector(nn.Module):
    """
    TRACK B (V8.1): Complete learned anomaly architecture wrapping VISTAAnomalyModel with:
      - Direct memory_guide_map residual fusion (eliminates V8.0 lossy inverse math!)
      - Multi-scale FPN HighResRGBSkipEncoder fusing BOTH H/4 and H/2 RGB+edge features
      - Optional CategoryConditioningFiLM for unified 12-category VISTA-Full training
      - Optional LoRA adapter injection (`enable_lora`) for parameter-efficient fine-tuning
      - Active gradient flow to BOTH pixel decoder AND global classification head
      - Epistemic uncertainty estimation via neural-vs-memory disagreement
      - Defect-region extraction
    """
    TRACK_ID = "VISTA-Full"
    ARTIFACT_TYPE = "learned_model_checkpoint"

    def __init__(
        self,
        *,
        image_size: int = 518,
        coreset_max_patches: int = 2000,
        pretrained: bool = True,
        backbone_offline_only: bool = True,
        scoring_mode: str = "hybrid",
        memory_fusion_weight: float = 0.45,
        use_highres_skip: bool = True,
        use_fpn_skip: bool = True,
        use_category_conditioning: bool = False,
        num_categories: int = 13,
        category_embed_dim: int = 32,
        learnable_fusion_gate: bool = True,
        memory_guide_layers: Optional[List[int]] = None,
        category: str = "generic",
    ):
        super().__init__()
        self.use_highres_skip = bool(use_highres_skip)
        self.use_fpn_skip = bool(use_fpn_skip)
        self.use_category_conditioning = bool(use_category_conditioning)
        self.learnable_fusion_gate = bool(learnable_fusion_gate)
        self.num_categories = int(num_categories)
        self.lora_enabled = False
        self._category_memory_banks: Dict[int, Tuple[torch.Tensor, Dict[str, float]]] = {}

        self.core = VISTAAnomalyModel(
            image_size=image_size,
            coreset_max_patches=coreset_max_patches,
            pretrained=pretrained,
            backbone_offline_only=backbone_offline_only,
            scoring_mode=scoring_mode,
            memory_fusion_weight=memory_fusion_weight,
            memory_guide_layers=memory_guide_layers,
            category=category,
        )

        # Learnable gate logit initialized to inverse-sigmoid of memory_fusion_weight
        init_w = float(np.clip(memory_fusion_weight, 0.05, 0.95))
        init_logit = float(np.log(init_w / (1.0 - init_w)))
        self.gate_logit = nn.Parameter(torch.tensor(init_logit), requires_grad=learnable_fusion_gate)

        # Register Sobel kernels for explicit edge-magnitude channel in HighRes skip
        sx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
        sy = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)
        self.register_buffer("_sobel_x", sx)
        self.register_buffer("_sobel_y", sy)

        if self.use_highres_skip:
            in_c = 4 if self.use_fpn_skip else 3  # RGB + Sobel edge magnitude in V8.1 FPN mode
            self.highres_encoder = HighResRGBSkipEncoder(in_chans=in_c, c_half=16, c_quarter=32)
            if self.use_fpn_skip:
                # Fuses BOTH H/4 (semantic edge context) AND H/2 (sub-patch detail) — fixes V8.0 dead f_quarter!
                self.q_proj = nn.Sequential(
                    nn.Conv2d(32 + 1, 16, kernel_size=3, padding=1, bias=False),
                    nn.GroupNorm(num_groups=4, num_channels=16),
                    nn.GELU(),
                )
            else:
                self.q_proj = None
            if self.use_category_conditioning:
                self.cat_film = CategoryConditioningFiLM(num_categories=num_categories, embed_dim=category_embed_dim, channels=16)
            else:
                self.cat_film = None
            refine_in = 16 + 1 + (16 if self.use_fpn_skip else 0)
            self.highres_refine = nn.Sequential(
                nn.Conv2d(refine_in, 16, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(num_groups=4, num_channels=16),
                nn.GELU(),
                nn.Conv2d(16, 1, kernel_size=1),
            )
            # Zero-init final residual refinement so training starts smoothly at core output
            nn.init.zeros_(self.highres_refine[-1].weight)
            nn.init.zeros_(self.highres_refine[-1].bias)
        else:
            self.highres_encoder = None
            self.highres_refine = None
            self.q_proj = None
            self.cat_film = None

    def enable_lora(self, rank: int = 8, alpha: float = 16.0, last_n_blocks: int = 4) -> int:
        n = inject_lora_into_dinov2(self.core.encoder, rank=rank, alpha=alpha, last_n_blocks=last_n_blocks)
        self.lora_enabled = n > 0
        return n

    def register_category_memory_bank(
        self,
        cat_idx: int,
        patches: torch.Tensor,
        ref_stats: Dict[str, float],
    ) -> None:
        """
        V8.2: Registers a dedicated per-category memory bank (e.g. 4,000 patches/cat
        for full [4,8,12] DINOv2) so unified multi-category VISTA-Full never degrades
        by cramming 12 categories into one 2,000-patch bank.
        """
        self._category_memory_banks[int(cat_idx)] = (patches.detach().cpu(), dict(ref_stats))

    def _activate_category_memory(self, cat_idx: int) -> None:
        if cat_idx in self._category_memory_banks:
            mem_t, r_stats = self._category_memory_banks[cat_idx]
            dev = next(self.parameters()).device
            self.core.nominal_memory.patches = mem_t.to(dev)
            self.core.nominal_memory.ref_stats = r_stats
            self.core.nominal_memory.feature_dim = int(mem_t.shape[1])

    def _select_memory_for_batch(self, category_ids: Optional[torch.Tensor]) -> None:
        if category_ids is None or not self._category_memory_banks:
            return
        # For batch_size=1 or homogeneous category batch, swap cleanly to category's own bank
        uniq = torch.unique(category_ids)
        if uniq.numel() == 1:
            self._activate_category_memory(int(uniq.item()))

    @property
    def encoder(self):
        return self.core.encoder

    @property
    def nominal_memory(self):
        return self.core.nominal_memory

    def get_provenance(self) -> Dict[str, Any]:
        return {
            "track_id": self.TRACK_ID,
            "artifact_type": self.ARTIFACT_TYPE,
            "use_highres_skip": self.use_highres_skip,
            "use_fpn_skip": self.use_fpn_skip,
            "use_category_conditioning": self.use_category_conditioning,
            "lora_enabled": self.lora_enabled,
            "learnable_fusion_gate": self.learnable_fusion_gate,
            "learned_memory_gate": round(float(torch.sigmoid(self.gate_logit).detach().cpu().item()), 4),
            "scoring_mode": self.core.scoring_mode,
            "backbone": self.core.get_backbone_provenance(),
        }

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
        category_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        # V8.2: Activate dedicated per-category memory bank when registered
        self._select_memory_for_batch(category_ids)
        out = self.core(x, return_aux=return_aux)
        pixel_logits = out["pixel_logits"]
        H, W = x.shape[-2:]

        if self.use_highres_skip and self.highres_encoder is not None and self.highres_refine is not None:
            if self.use_fpn_skip:
                # Luminance Sobel edge-magnitude channel sharpens hairline scratches & tiny pinholes
                gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]).to(dtype=self._sobel_x.dtype)
                gx = F.conv2d(gray, self._sobel_x, padding=1)
                gy = F.conv2d(gray, self._sobel_y, padding=1)
                edge_mag = torch.sqrt(gx * gx + gy * gy + 1e-6).to(dtype=x.dtype)
                hr_in = torch.cat([x, edge_mag], dim=1)
            else:
                hr_in = x

            f_half, f_quarter = self.highres_encoder(hr_in)
            low_logits_h = F.interpolate(pixel_logits, size=f_half.shape[-2:], mode="bilinear", align_corners=False)

            if self.use_fpn_skip and self.q_proj is not None:
                low_logits_q = F.interpolate(pixel_logits, size=f_quarter.shape[-2:], mode="bilinear", align_corners=False)
                q_ctx = self.q_proj(torch.cat([f_quarter, torch.sigmoid(low_logits_q)], dim=1))
                q_up = F.interpolate(q_ctx, size=f_half.shape[-2:], mode="bilinear", align_corners=False)
                if self.cat_film is not None and category_ids is not None:
                    f_half = self.cat_film(f_half, category_ids)
                ref_in = torch.cat([f_half, q_up, torch.sigmoid(low_logits_h)], dim=1)
            else:
                if self.cat_film is not None and category_ids is not None:
                    f_half = self.cat_film(f_half, category_ids)
                ref_in = torch.cat([f_half, torch.sigmoid(low_logits_h)], dim=1)

            delta_half = self.highres_refine(ref_in)
            delta_full = F.interpolate(delta_half, size=(H, W), mode="bilinear", align_corners=False)
            pixel_logits = pixel_logits + delta_full

        neural_map = torch.sigmoid(pixel_logits)
        gate = torch.sigmoid(self.gate_logit)

        # Use direct memory_guide_map from core (fixes V8.0 lossy inverse subtraction!)
        guide_up = out.get("memory_guide_map")
        if guide_up is not None:
            anomaly_map = (1.0 - gate) * neural_map + gate * guide_up
            disagreement = torch.abs(neural_map - guide_up).mean(dim=(1, 2, 3))
        else:
            anomaly_map = neural_map
            disagreement = torch.zeros(x.shape[0], device=x.device)

        head_score = out["score_components"]["head_score"]
        raw_mem = out["score_components"]["raw_memory_distance"] if self.core.nominal_memory.is_fitted else None
        img_score, comps = self.core.compute_image_score(anomaly_map, head_score, raw_memory_distance=raw_mem)

        out["pixel_logits"] = pixel_logits
        out["neural_map"] = neural_map
        out["anomaly_map"] = anomaly_map
        out["image_score"] = img_score
        out["score_components"] = comps
        out["uncertainty_disagreement"] = disagreement
        out["memory_gate"] = float(gate.detach().cpu().item())
        return out

    def compute_loss(self, pred: Dict[str, Any], target_mask: torch.Tensor, target_label: torch.Tensor, **kwargs) -> Dict[str, torch.Tensor]:
        return self.core.compute_loss(pred, target_mask, target_label, **kwargs)

    def save_checkpoint(self, path: str, extra_metadata: Optional[Dict[str, Any]] = None) -> str:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        meta = dict(extra_metadata or {})
        meta.update(self.get_provenance())
        payload = {
            "track_id": self.TRACK_ID,
            "artifact_type": self.ARTIFACT_TYPE,
            "state_dict": self.state_dict(),
            "memory_bank_state": self.core.nominal_memory.state_dict(),
            "use_highres_skip": self.use_highres_skip,
            "use_fpn_skip": self.use_fpn_skip,
            "use_category_conditioning": self.use_category_conditioning,
            "learnable_fusion_gate": self.learnable_fusion_gate,
            "metadata": meta,
        }
        tmp = f"{path}.tmp"
        torch.save(payload, tmp)
        os.replace(tmp, path)
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
        return h.hexdigest()

    def load_checkpoint(self, path: str, device: str = "cpu") -> Dict[str, Any]:
        payload = torch.load(path, map_location=device, weights_only=False)
        self.load_state_dict(payload["state_dict"], strict=False)
        if payload.get("memory_bank_state") is not None:
            self.core.nominal_memory.load_state_dict(payload["memory_bank_state"], device=device)
        return payload.get("metadata", {})


# ---------------------------------------------------------------------------
# TRACK C — VISTA-Verify (Optional Pretrained CLIP with Prompt Ensembles)
# ---------------------------------------------------------------------------

PROMPT_SUITES: Dict[str, Dict[str, List[str]]] = {
    "single_template_v74_a": {
        "normal": ["a photo of a normal, clean, flawless {cat} with no defects"],
        "anomaly": ["a close-up photo of a damaged, defective {cat} with a scratch, crack, stain, or missing part"],
    },
    "single_template_v74_b": {
        "normal": ["an intact undamaged {cat}"],
        "anomaly": ["a broken or faulty {cat}"],
    },
    "ensemble_industrial_v8": {
        "normal": [
            "a photo of a normal {cat}",
            "a photo of a clean, flawless {cat} with no defects",
            "a close-up photo of an undamaged {cat}",
            "a quality inspection photo of a good {cat}",
            "a sharp studio photo of a perfect {cat}",
            "a photo of a {cat} without any scratches, cracks, or stains",
        ],
        "anomaly": [
            "a photo of a damaged {cat}",
            "a photo of a defective {cat} with a visible defect",
            "a close-up photo of a {cat} with a scratch, crack, or chip",
            "a photo of a {cat} with contamination, stain, or discoloration",
            "a photo of a {cat} with a missing or broken part",
            "a quality inspection photo of a faulty {cat} failing QC",
        ],
    },
    "ensemble_winclip_v8": {
        "normal": [
            "a cropped photo of the good {cat}.",
            "a close-up photo of a flawless {cat}.",
            "a bright photo of a clean {cat}.",
            "a photo of the {cat} for visual inspection, normal.",
            "a photo of the {cat} without damage.",
            "a photo of an unblemished {cat}.",
            "a photo of the intact {cat}.",
            "a photo of a manufacturing-grade {cat} with no defect.",
        ],
        "anomaly": [
            "a cropped photo of the damaged {cat}.",
            "a close-up photo of a defective {cat}.",
            "a photo of a flawed {cat}.",
            "a photo of the {cat} for visual inspection, anomaly.",
            "a photo of a {cat} with damage.",
            "a photo of a blemished {cat}.",
            "a photo of a cracked or broken {cat}.",
            "a photo of a {cat} with a missing piece or surface defect.",
        ],
    },
}


class VISTAVerifySubsystem:
    """
    TRACK C: Optional vision-language verification subsystem using verified CLIP ViT-B/16.
    Fixes V7.4 prompt sensitivity via multi-template prompt ensembles and validation-only
    suite selection. Strictly advisory — never replaces primary anomaly detector.
    """
    TRACK_ID = "VISTA-Verify"
    ADVISORY_ONLY = True

    def __init__(
        self,
        *,
        enabled: bool = True,
        pretrained: bool = True,
        offline_only: bool = True,
        allow_unavailable: bool = True,
        active_suite: str = "ensemble_industrial_v8",
        verifier: Optional[LanguageVerifier] = None,
    ):
        self.enabled = bool(enabled)
        self.active_suite = active_suite
        if verifier is not None:
            self.verifier = verifier
        else:
            self.verifier = LanguageVerifier(
                enabled=self.enabled,
                pretrained=pretrained,
                lazy_load=True,
                offline_only=offline_only,
                allow_unavailable=allow_unavailable,
            )
        self._ensemble_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

    def is_available(self, device: str = "cpu") -> bool:
        if not self.enabled:
            return False
        try:
            return bool(self.verifier.ensure_loaded(device=device))
        except PretrainedCLIPWeightsError:
            return False

    def get_provenance(self) -> Dict[str, Any]:
        return {
            "track_id": self.TRACK_ID,
            "advisory_only": self.ADVISORY_ONLY,
            "active_suite": self.active_suite,
            "verifier": self.verifier.get_provenance(),
        }

    @torch.inference_mode()
    def get_ensemble_text_features(
        self,
        category: str,
        suite_name: Optional[str] = None,
        device: str = "cpu",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        s_name = suite_name or self.active_suite
        if s_name not in PROMPT_SUITES:
            raise ValueError(f"Unknown prompt suite '{s_name}'. Available: {list(PROMPT_SUITES.keys())}")
        key = f"{s_name}::{category}"
        if key in self._ensemble_cache:
            n_f, a_f = self._ensemble_cache[key]
            return n_f.to(device), a_f.to(device)
        if not self.is_available(device=device):
            raise RuntimeError("CLIP model unavailable for ensemble encoding.")
        cat_txt = category.replace("_", " ")
        norm_prompts = [t.format(cat=cat_txt) for t in PROMPT_SUITES[s_name]["normal"]]
        anom_prompts = [t.format(cat=cat_txt) for t in PROMPT_SUITES[s_name]["anomaly"]]
        clip = self.verifier.clip
        assert clip is not None
        norm_e = F.normalize(clip.encode_text(norm_prompts).float().mean(dim=0, keepdim=True), p=2, dim=-1)
        anom_e = F.normalize(clip.encode_text(anom_prompts).float().mean(dim=0, keepdim=True), p=2, dim=-1)
        self._ensemble_cache[key] = (norm_e.cpu(), anom_e.cpu())
        return norm_e.to(device), anom_e.to(device)

    @torch.inference_mode()
    def score_image_cosine_margin(
        self,
        image: Union[Image.Image, np.ndarray],
        category: str,
        suite_name: Optional[str] = None,
        device: str = "cpu",
    ) -> Optional[float]:
        """Returns raw cosine similarity margin (sim_anomaly - sim_normal), NOT a probability."""
        if not self.is_available(device=device):
            return None
        clip = self.verifier.clip
        assert clip is not None
        norm_e, anom_e = self.get_ensemble_text_features(category, suite_name=suite_name, device=device)
        im_f = clip.encode_image(image).to(device)
        s_norm = float(clip.compute_similarity(im_f, norm_e).squeeze().item())
        s_anom = float(clip.compute_similarity(im_f, anom_e).squeeze().item())
        return s_anom - s_norm

    def select_best_prompt_suite(
        self,
        suite_scores_on_val: Dict[str, float],
        *,
        source_partition: str = "val_select",
    ) -> str:
        """Selects prompt suite strictly on validation data (never blind test)."""
        validate_split_usage(source_partition, "prompt_selection")
        if not suite_scores_on_val:
            raise ValueError("Empty validation scores for prompt selection.")
        best_name = max(suite_scores_on_val.items(), key=lambda kv: kv[1])[0]
        self.active_suite = best_name
        return best_name
