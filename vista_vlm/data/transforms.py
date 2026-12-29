"""
VISTA-VLM Canonical Image & Mask Preprocessing (V7.4).
======================================================
Guarantees mathematically correct binary conversion of ALL industrial mask formats
BEFORE nearest-neighbor spatial resizing:
  - PIL masks: L, 1, P, I, I;16, RGB, RGBA
  - NumPy arrays: bool, uint8, uint16, int32, int64, float32, float64
  - PyTorch tensors: any integer, bool, or float tensor
  - 0/1 binary masks
  - 0/255 binary masks
  - Integer instance-ID masks ({0, 1, 2, ..., N} including IDs >= 128!)
  - All-zero normal masks
  - Single-pixel and thin-line defects (preserved via nearest-neighbor resize)
  - Floating-point masks with explicit continuous threshold (no silent multiclass
    probability conversion).
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np
from PIL import Image
import torch
import torchvision.transforms.functional as TF

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def canonicalize_binary_mask(
    mask: Union[Image.Image, np.ndarray, torch.Tensor],
    *,
    float_threshold: float = 0.2,
    strict_multiclass_float: bool = True,
) -> Image.Image:
    """
    Converts any supported mask format into a canonical uint8 PIL 'L' mask with
    values strictly in {0, 255} BEFORE spatial resizing.
    """
    if isinstance(mask, torch.Tensor):
        m_np = mask.detach().cpu().numpy()
    elif isinstance(mask, Image.Image):
        if mask.mode in ("RGB", "RGBA"):
            arr_rgb = np.array(mask)[..., :3]
            m_np = np.max(arr_rgb, axis=-1)
        elif mask.mode == "1":
            m_np = np.array(mask, dtype=np.uint8)
        else:
            m_np = np.array(mask)
    elif isinstance(mask, np.ndarray):
        m_np = mask
    else:
        raise TypeError(f"Unsupported mask type: {type(mask)}")

    m_np = np.squeeze(m_np)
    if m_np.ndim == 3:
        if m_np.shape[-1] in (3, 4):
            m_np = np.max(m_np[..., :3], axis=-1)
        elif m_np.shape[0] in (1, 3, 4):
            m_np = np.max(m_np[:3], axis=0)
        else:
            raise ValueError(f"Unsupported 3D mask shape: {m_np.shape}")
    if m_np.ndim != 2:
        raise ValueError(f"Expected 2D mask after squeezing, got shape {m_np.shape}")

    if m_np.dtype == np.bool_:
        binary = m_np.astype(np.uint8) * 255
    elif np.issubdtype(m_np.dtype, np.integer):
        binary = (m_np > 0).astype(np.uint8) * 255
    elif np.issubdtype(m_np.dtype, np.floating):
        if not np.isfinite(m_np).all():
            raise ValueError("Mask contains non-finite values (NaN/Inf).")
        m_max = float(np.max(m_np)) if m_np.size > 0 else 0.0
        m_min = float(np.min(m_np)) if m_np.size > 0 else 0.0
        if m_min < 0.0:
            raise ValueError(f"Mask contains negative values (min={m_min}).")
        if m_max == 0.0:
            binary = np.zeros_like(m_np, dtype=np.uint8)
        elif m_max <= 1.0:
            binary = (m_np > float_threshold).astype(np.uint8) * 255
        elif np.allclose(m_np, np.round(m_np)):
            binary = (m_np > 0.0).astype(np.uint8) * 255
        elif strict_multiclass_float:
            raise ValueError(
                f"Ambiguous non-integer float mask with max={m_max:.4f} > 1.0. "
                "Provide an explicit semantic conversion rule before binarization."
            )
        else:
            binary = (m_np > float_threshold).astype(np.uint8) * 255
    else:
        raise TypeError(f"Unsupported mask dtype: {m_np.dtype}")

    return Image.fromarray(binary, mode="L")


class VISTATransform:
    """
    Standard preprocessing for VISTA-VLM (V7.4).
    Resizes images with bicubic antialiasing + ImageNet normalization, and
    canonicalizes ALL mask formats strictly BEFORE nearest-neighbor resizing.
    """

    def __init__(self, image_size: int = 518, is_training: bool = False, mask_float_threshold: float = 0.2):
        self.image_size = (image_size, image_size) if isinstance(image_size, int) else image_size
        self.is_training = is_training
        self.mask_float_threshold = mask_float_threshold
        self.mean = IMAGENET_MEAN
        self.std = IMAGENET_STD

    def __call__(
        self,
        image: Union[Image.Image, np.ndarray, torch.Tensor],
        mask: Optional[Union[Image.Image, np.ndarray, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if isinstance(image, np.ndarray):
            if image.ndim == 2:
                image = Image.fromarray(image).convert("RGB")
            else:
                image = Image.fromarray(image.astype(np.uint8))
        elif isinstance(image, torch.Tensor):
            if image.ndim == 3 and image.shape[0] in (1, 3):
                image = Image.fromarray((image.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))

        if isinstance(image, Image.Image):
            image = image.convert("RGB")
        else:
            raise ValueError(f"Unsupported image type: {type(image)}")

        img_resized = TF.resize(image, self.image_size, interpolation=TF.InterpolationMode.BICUBIC, antialias=True)
        img_tensor = TF.to_tensor(img_resized)
        img_norm = TF.normalize(img_tensor, mean=self.mean, std=self.std)

        if mask is not None:
            canon_mask = canonicalize_binary_mask(mask, float_threshold=self.mask_float_threshold)
            mask_resized = TF.resize(canon_mask, self.image_size, interpolation=TF.InterpolationMode.NEAREST)
            mask_np = (np.array(mask_resized) > 0).astype(np.float32)
            mask_binary = torch.from_numpy(mask_np).unsqueeze(0)
        else:
            mask_binary = torch.zeros((1, self.image_size[0], self.image_size[1]), dtype=torch.float32)

        return img_norm, mask_binary


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """Converts normalized tensor back to displayable uint8 numpy image."""
    t = tensor.detach().cpu().clone()
    if t.ndim == 4:
        t = t.squeeze(0)
    for c in range(3):
        t[c] = t[c] * IMAGENET_STD[c] + IMAGENET_MEAN[c]
    t = torch.clamp(t, 0.0, 1.0)
    return (t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
