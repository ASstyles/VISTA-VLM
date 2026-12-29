import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional
from vista_vlm.models.backbones.dinov2 import dinov2_vits14
from vista_vlm.models.memory_bank import coreset_approx_greedy_k_center, coreset_greedy_k_center
from vista_vlm.utils.registry import BASELINE_REGISTRY

@BASELINE_REGISTRY.register("patchcore")
class PatchCore(nn.Module):
    """
    PatchCore Anomaly Detection Baseline (Phase 3 & V6.0).
    Constructs a genuine Greedy k-Center coreset memory bank of intermediate patch features.
    Computes k-NN distance maps at test time for pixel- and image-level anomaly scoring.
    """
    def __init__(
        self,
        embed_dim: int = 384,
        coreset_sampling_ratio: float = 0.10,
        image_size: int = 518,
        k_neighbors: int = 3,
        use_approx_k_center: bool = True,
        l2_normalize: bool = True,
        max_coreset_patches: int = 1000,
        **kwargs
    ):
        super().__init__()
        self.image_size = image_size
        self.coreset_ratio = kwargs.get("coreset_ratio", coreset_sampling_ratio)
        self.k_neighbors = kwargs.get("n_neighbors", k_neighbors)
        self.use_approx_k_center = use_approx_k_center
        self.l2_normalize = l2_normalize
        self.max_coreset_patches = max_coreset_patches
        self.encoder = dinov2_vits14(
            img_size=image_size,
            out_indices=[4, 8],
            pretrained=kwargs.get("pretrained", True),
            offline_only=kwargs.get("offline_only", False),
        )
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()

        self.memory_bank: Optional[torch.Tensor] = None

    def _extract_patches(self, x: torch.Tensor) -> torch.Tensor:
        feat_dict = self.encoder(x)
        pf = feat_dict["patch_features"]
        if self.l2_normalize:
            pf = [F.normalize(f, p=2.0, dim=1) for f in pf]
        return torch.cat(pf, dim=1)

    def fit(self, dataloader: torch.utils.data.DataLoader, device: str = "cpu"):
        """Extracts patch features from normal training images and builds coreset memory bank."""
        self.encoder.to(device)
        patch_list = []

        with torch.no_grad():
            for batch in dataloader:
                images = batch["image"].to(device)
                feats = self._extract_patches(images)
                B, C, H, W = feats.shape
                flat_patches = feats.permute(0, 2, 3, 1).reshape(-1, C)
                patch_list.append(flat_patches.cpu())

        all_patches = torch.cat(patch_list, dim=0) # [N_patches, C]
        total_p = all_patches.shape[0]
        n_coreset = min(self.max_coreset_patches, max(10, int(total_p * self.coreset_ratio)))

        # Genuine Greedy k-Center coreset selection
        if n_coreset >= total_p:
            coreset_t = all_patches
        elif self.use_approx_k_center:
            coreset_t, _ = coreset_approx_greedy_k_center(all_patches, n_coreset, proj_dim=64, seed=42)
        else:
            coreset_t, _ = coreset_greedy_k_center(all_patches, n_coreset, seed=42)

        self.memory_bank = coreset_t.to(device)

    def predict(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Computes anomaly score and spatial anomaly map.
        Args:
            x: Input image tensor [B, 3, H, W]
        Returns:
            image_score: [B]
            anomaly_map: [B, 1, H, W]
        """
        if self.memory_bank is None:
            raise RuntimeError("PatchCore memory bank is empty. Call fit() first.")

        device = x.device
        self.encoder.to(device)
        mem = self.memory_bank.to(device)

        with torch.no_grad():
            feats = self._extract_patches(x) # [B, C, 37, 37]
            B, C, H, W = feats.shape
            patches = feats.permute(0, 2, 3, 1).reshape(B, H * W, C)

            # Compute min distance from each patch to memory bank
            dist_maps = []
            for b in range(B):
                p_b = patches[b] # [H*W, C]
                dists = torch.cdist(p_b, mem, p=2.0) # [H*W, N_mem]
                min_dists, _ = torch.topk(dists, k=min(self.k_neighbors, mem.shape[0]), dim=1, largest=False)
                score_per_patch = min_dists[:, 0] # Nearest neighbor distance
                dist_map = score_per_patch.reshape(1, 1, H, W)
                dist_maps.append(dist_map)

            dist_tensor = torch.cat(dist_maps, dim=0) # [B, 1, H, W]
            anomaly_map = F.interpolate(dist_tensor, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
            image_score = anomaly_map.view(B, -1).max(dim=1)[0]

        return {
            "image_score": image_score,
            "anomaly_map": anomaly_map
        }
