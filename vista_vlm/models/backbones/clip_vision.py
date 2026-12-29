"""
VISTA-VLM V7.4 Vision-Language Backbone (Authentic Pretrained CLIP + Test Stub).
================================================================================
Replaces V7.3's randomly initialized CLIP stub & character-level tokenizer with an
authentic, cryptographically verified pretrained CLIP ViT-B/16 model wrapped around
Hugging Face's official `transformers.CLIPModel` and `transformers.CLIPProcessor`
(`openai/clip-vit-base-patch16`).

Security & Scientific Guarantees:
  1. Defaults to `pretrained=True` with NO silent fallback to random weights.
  2. Pinned upstream revision SHA and SHA-256 verification of `pytorch_model.bin`
     BEFORE weights are loaded (`trust_remote_code=False`).
  3. Strict config.json validation (`CLIPModel`, `projection_dim=512`, ViT-B/16).
  4. Strict loading check rejecting ANY `missing_keys`, `unexpected_keys`,
     `mismatched_keys`, or `error_msgs`.
  5. Offline cache support and explicit `local_checkpoint_path` /
     `VISTA_CLIP_LOCAL_PATH` environment variable.
  6. Legacy custom randomly-initialized encoders + char tokenizer are retained
     STRICTLY for isolated unit tests (`pretrained=False`) and explicitly tagged
     `weights_status = "uninitialized_random_test_only"`.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from vista_vlm.utils.logger import setup_logger

logger = setup_logger("vista_vlm.clip")

OFFICIAL_CLIP_SPECS: Dict[str, Dict[str, Any]] = {
    "openai/clip-vit-base-patch16": {
        "model_id": "openai/clip-vit-base-patch16",
        "revision": "57c216476eefef5ab752ec549e440a49ae4ae5f3",
        "weights_filename": "pytorch_model.bin",
        "weights_sha256": "ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0",
        "expected_architecture": "CLIPModel",
        "projection_dim": 512,
        "vision_hidden_size": 768,
        "vision_patch_size": 16,
        "vision_image_size": 224,
        "text_hidden_size": 512,
        "text_max_length": 77,
        "tokenizer_files": [
            "config.json",
            "preprocessor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "special_tokens_map.json",
        ],
    },
}


class PretrainedCLIPWeightsError(RuntimeError):
    """Raised when authentic pretrained CLIP weights cannot be verified or loaded."""


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _validate_clip_config(cfg_dict: Dict[str, Any], spec: Dict[str, Any], source: str) -> None:
    archs = cfg_dict.get("architectures", [])
    if spec["expected_architecture"] not in archs:
        raise PretrainedCLIPWeightsError(
            f"Incompatible CLIP checkpoint architecture at '{source}': "
            f"expected '{spec['expected_architecture']}', got {archs}."
        )
    v_cfg = cfg_dict.get("vision_config", {})
    t_cfg = cfg_dict.get("text_config", {})
    checks = {
        "projection_dim": (cfg_dict.get("projection_dim"), spec["projection_dim"]),
        "vision_config.hidden_size": (v_cfg.get("hidden_size"), spec["vision_hidden_size"]),
        "vision_config.patch_size": (v_cfg.get("patch_size"), spec["vision_patch_size"]),
        "vision_config.image_size": (v_cfg.get("image_size"), spec["vision_image_size"]),
        "text_config.hidden_size": (t_cfg.get("hidden_size"), spec["text_hidden_size"]),
    }
    mismatches = [f"{k}: expected={exp}, got={act}" for k, (act, exp) in checks.items() if act != exp]
    if mismatches:
        raise PretrainedCLIPWeightsError(f"Incompatible CLIP config at '{source}': " + "; ".join(mismatches))


def _resolve_and_verify_clip_snapshot(
    model_id: str = "openai/clip-vit-base-patch16",
    revision: Optional[str] = None,
    local_checkpoint_path: Optional[str] = None,
    offline_only: bool = False,
    expected_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    spec = OFFICIAL_CLIP_SPECS.get(model_id)
    if spec is None:
        raise PretrainedCLIPWeightsError(f"Unsupported CLIP model_id: '{model_id}'.")

    eff_revision = revision if revision is not None else spec["revision"]
    eff_sha256 = expected_sha256 if expected_sha256 is not None else spec["weights_sha256"]
    w_name = spec["weights_filename"]
    env_local = os.environ.get("VISTA_CLIP_LOCAL_PATH")
    candidate_local = local_checkpoint_path or env_local

    if candidate_local is not None:
        if not os.path.isdir(candidate_local):
            raise PretrainedCLIPWeightsError(
                f"Specified local CLIP checkpoint directory does not exist: '{candidate_local}'."
            )
        snapshot_dir = os.path.abspath(candidate_local)
        cfg_path = os.path.join(snapshot_dir, "config.json")
        w_path = os.path.join(snapshot_dir, w_name)
        if not os.path.isfile(cfg_path) or not os.path.isfile(w_path):
            raise PretrainedCLIPWeightsError(
                f"Incomplete local CLIP snapshot at '{snapshot_dir}'. Expected 'config.json' and '{w_name}'."
            )
        source_mode = "local_checkpoint_path"
    else:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise PretrainedCLIPWeightsError(
                "Missing dependency 'huggingface_hub'. Install via `pip install huggingface-hub transformers`."
            ) from exc

        try:
            for fname in spec["tokenizer_files"]:
                hf_hub_download(
                    repo_id=model_id,
                    filename=fname,
                    revision=eff_revision,
                    local_files_only=offline_only,
                )
            cfg_path = hf_hub_download(
                repo_id=model_id,
                filename="config.json",
                revision=eff_revision,
                local_files_only=offline_only,
            )
            w_path = hf_hub_download(
                repo_id=model_id,
                filename=w_name,
                revision=eff_revision,
                local_files_only=offline_only,
            )
        except Exception as exc:
            raise PretrainedCLIPWeightsError(
                f"Unable to load official pretrained CLIP weights for '{model_id}' "
                f"(revision={eff_revision}, offline_only={offline_only}).\n"
                f"Underlying error: {exc}\n"
                "Silent fallback to randomly initialized CLIP weights is DISABLED in V7.4."
            ) from exc
        snapshot_dir = os.path.dirname(w_path)
        source_mode = "huggingface_cache_offline" if offline_only else "huggingface_hub_pinned"

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg_dict = json.load(f)
    _validate_clip_config(cfg_dict, spec, snapshot_dir)

    actual_sha256 = _sha256_file(w_path)
    if eff_sha256 is not None and actual_sha256 != eff_sha256:
        raise PretrainedCLIPWeightsError(
            f"SHA-256 integrity verification FAILED for '{w_path}'.\n"
            f"  Expected: {eff_sha256}\n"
            f"  Actual:   {actual_sha256}\n"
            "Refusing to load corrupted or unverified CLIP weights."
        )

    return {
        "model_id": model_id,
        "revision": eff_revision,
        "snapshot_dir": snapshot_dir,
        "weights_path": w_path,
        "config_path": cfg_path,
        "checkpoint_sha256": actual_sha256,
        "expected_sha256": eff_sha256,
        "sha256_verified": bool(eff_sha256 is not None and actual_sha256 == eff_sha256),
        "source_mode": source_mode,
        "projection_dim": spec["projection_dim"],
    }


def _extract_feature_tensor(out: Any) -> torch.Tensor:
    """Normalizes Transformers 4.x/5.x CLIP get_*_features return value to a raw Tensor."""
    if isinstance(out, torch.Tensor):
        return out
    for attr in ("pooler_output", "image_embeds", "text_embeds", "last_hidden_state"):
        val = getattr(out, attr, None)
        if isinstance(val, torch.Tensor):
            return val[:, 0] if (attr == "last_hidden_state" and val.ndim == 3) else val
    raise TypeError(f"Unexpected CLIP feature output type: {type(out)}")


class PretrainedCLIPModel(nn.Module):
    """
    Production vision-language adapter wrapping official Hugging Face
    `transformers.CLIPModel` and `transformers.CLIPProcessor` (`openai/clip-vit-base-patch16`).
    """

    def __init__(
        self,
        model_id: str = "openai/clip-vit-base-patch16",
        revision: Optional[str] = None,
        local_checkpoint_path: Optional[str] = None,
        offline_only: bool = True,
        expected_sha256: Optional[str] = None,
    ):
        super().__init__()
        meta = _resolve_and_verify_clip_snapshot(
            model_id=model_id,
            revision=revision,
            local_checkpoint_path=local_checkpoint_path,
            offline_only=offline_only,
            expected_sha256=expected_sha256,
        )

        try:
            from transformers import CLIPModel as HFCLIPModel, CLIPProcessor
        except ImportError as exc:
            raise PretrainedCLIPWeightsError(
                "Missing dependency 'transformers'. Install via `pip install transformers>=4.40.0`."
            ) from exc

        model, loading_info = HFCLIPModel.from_pretrained(
            meta["snapshot_dir"],
            local_files_only=True,
            trust_remote_code=False,
            output_loading_info=True,
        )
        missing = sorted(loading_info.get("missing_keys") or [])
        unexpected = sorted(loading_info.get("unexpected_keys") or [])
        mismatched = sorted(loading_info.get("mismatched_keys") or [])
        err_msgs = list(loading_info.get("error_msgs") or [])
        if missing or unexpected or mismatched or err_msgs:
            raise PretrainedCLIPWeightsError(
                f"Strict CLIP loading failed for '{meta['model_id']}': "
                f"missing={missing}, unexpected={unexpected}, mismatched={mismatched}, errors={err_msgs}."
            )

        processor = CLIPProcessor.from_pretrained(
            meta["snapshot_dir"],
            local_files_only=True,
            trust_remote_code=False,
        )

        self.model = model
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.pretrained = True
        self.weights_status = "pretrained_verified"
        self.model_id = meta["model_id"]
        self.revision = meta["revision"]
        self.checkpoint_sha256 = meta["checkpoint_sha256"]
        self.sha256_verified = meta["sha256_verified"]
        self.source_mode = meta["source_mode"]
        self.snapshot_dir = meta["snapshot_dir"]
        self.embed_dim = meta["projection_dim"]
        self.loading_info = {
            "missing_keys": missing,
            "unexpected_keys": unexpected,
            "mismatched_keys": mismatched,
            "error_msgs": err_msgs,
        }

        for p in self.model.parameters():
            p.requires_grad = False
        self.model.eval()

        logger.info(
            f"Loaded verified pretrained {self.model_id} (rev={self.revision[:10]}, "
            f"sha256={self.checkpoint_sha256[:12]}..., source={self.source_mode}, "
            f"missing=0, unexpected=0)"
        )

    def get_provenance(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "upstream_class": "transformers.CLIPModel",
            "tokenizer_class": type(self.tokenizer).__name__,
            "revision": self.revision,
            "checkpoint_sha256": self.checkpoint_sha256,
            "sha256_verified": self.sha256_verified,
            "weights_status": self.weights_status,
            "source_mode": self.source_mode,
            "embed_dim": self.embed_dim,
            "loading_info": self.loading_info,
        }

    def preprocess_pil(self, images: Union[Image.Image, np.ndarray, List[Image.Image]]) -> torch.Tensor:
        if isinstance(images, np.ndarray):
            images = [Image.fromarray(images.astype(np.uint8)).convert("RGB")]
        elif isinstance(images, Image.Image):
            images = [images.convert("RGB")]
        inputs = self.processor(images=images, return_tensors="pt")
        return inputs["pixel_values"]

    @torch.inference_mode()
    def encode_image(
        self,
        image: Union[torch.Tensor, Image.Image, np.ndarray, List[Image.Image]],
        return_patches: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        device = next(self.model.parameters()).device
        if not isinstance(image, torch.Tensor):
            pixel_values = self.preprocess_pil(image).to(device)
        else:
            pixel_values = image.to(device)
            if pixel_values.shape[-2:] != (224, 224):
                pixel_values = F.interpolate(pixel_values, size=(224, 224), mode="bicubic", align_corners=False)

        if not return_patches:
            feats = _extract_feature_tensor(self.model.get_image_features(pixel_values=pixel_values))
            return F.normalize(feats.float(), p=2, dim=-1)

        vis_out = self.model.vision_model(pixel_values=pixel_values)
        seq = vis_out.last_hidden_state
        cls_feat = F.normalize(self.model.visual_projection(seq[:, 0, :]).float(), p=2, dim=-1)
        patch_tokens = F.normalize(self.model.visual_projection(seq[:, 1:, :]).float(), p=2, dim=-1)
        B, N, D = patch_tokens.shape
        g = int(round(N ** 0.5))
        patch_grid = patch_tokens.permute(0, 2, 1).reshape(B, D, g, g)
        return cls_feat, patch_grid

    @torch.inference_mode()
    def encode_text(self, texts: List[str]) -> torch.Tensor:
        device = next(self.model.parameters()).device
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        feats = _extract_feature_tensor(self.model.get_text_features(**inputs))
        return F.normalize(feats.float(), p=2, dim=-1)

    def compute_similarity(self, image_features: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
        """Computes cosine similarity in [-1, 1] (NOT a calibrated probability)."""
        img_n = F.normalize(image_features.float(), p=2, dim=-1)
        txt_n = F.normalize(text_features.float(), p=2, dim=-1)
        return img_n @ txt_n.T


# ---------------------------------------------------------------------------
# Legacy Uninitialized CLIP Stub — STRICTLY FOR ISOLATED UNIT TESTS ONLY
# ---------------------------------------------------------------------------

class CLIPVisionTransformer(nn.Module):
    """Legacy uninitialized CLIP ViT-B/16 stub (test-only; NOT pretrained)."""

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 768,
        out_dim: int = 512,
        depth: int = 12,
        num_heads: int = 12,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2

        self.conv1 = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size, bias=False)
        self.class_embedding = nn.Parameter(torch.randn(embed_dim))
        self.positional_embedding = nn.Parameter(torch.randn(self.num_patches + 1, embed_dim))
        self.ln_pre = nn.LayerNorm(embed_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * 4),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth, enable_nested_tensor=False)
        self.ln_post = nn.LayerNorm(embed_dim)
        self.proj = nn.Parameter(torch.randn(embed_dim, out_dim) * (embed_dim ** -0.5))

    def forward(self, x: torch.Tensor, return_patches: bool = False) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if x.shape[-2:] != (self.img_size, self.img_size):
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bicubic", align_corners=False)

        B = x.shape[0]
        x = self.conv1(x)
        grid_h, grid_w = x.shape[-2:]
        x = x.reshape(B, x.shape[1], -1).permute(0, 2, 1)

        cls_token = self.class_embedding.to(x.dtype) + torch.zeros(B, 1, x.shape[-1], dtype=x.dtype, device=x.device)
        x = torch.cat([cls_token, x], dim=1)
        x = x + self.positional_embedding.to(x.dtype)
        x = self.ln_pre(x)

        x = self.transformer(x)
        cls_out = self.ln_post(x[:, 0, :])
        feat = F.normalize(cls_out @ self.proj, p=2, dim=-1)

        if not return_patches:
            return feat

        patch_out = F.normalize(self.ln_post(x[:, 1:, :]) @ self.proj, p=2, dim=-1)
        patch_grid = patch_out.permute(0, 2, 1).reshape(B, self.proj.shape[1], grid_h, grid_w)
        return feat, patch_grid


class SimpleCLIPTokenizer:
    """Legacy character-level tokenizer retained strictly for isolated unit tests."""

    def __init__(self, context_length: int = 77):
        self.context_length = context_length
        self.vocab = {"<pad>": 0, "<start>": 1, "<end>": 2}
        for c in [chr(i) for i in range(32, 127)]:
            self.vocab[c] = len(self.vocab)

    def encode(self, text: str) -> List[int]:
        tokens = [self.vocab["<start>"]]
        for char in text.lower():
            tokens.append(self.vocab.get(char, self.vocab["<pad>"]))
        tokens.append(self.vocab["<end>"])
        if len(tokens) > self.context_length:
            tokens = tokens[: self.context_length - 1] + [self.vocab["<end>"]]
        else:
            tokens = tokens + [self.vocab["<pad>"]] * (self.context_length - len(tokens))
        return tokens

    def __call__(self, texts: List[str]) -> torch.Tensor:
        return torch.tensor([self.encode(t) for t in texts], dtype=torch.long)


class CLIPTextTransformer(nn.Module):
    """Legacy uninitialized CLIP text encoder stub (test-only; NOT pretrained)."""

    def __init__(
        self,
        vocab_size: int = 256,
        embed_dim: int = 512,
        out_dim: int = 512,
        context_length: int = 77,
        depth: int = 6,
        num_heads: int = 8,
    ):
        super().__init__()
        self.context_length = context_length
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.positional_embedding = nn.Parameter(torch.randn(context_length, embed_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * 4),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth, enable_nested_tensor=False)
        self.ln_final = nn.LayerNorm(embed_dim)
        self.text_projection = nn.Parameter(torch.randn(embed_dim, out_dim) * (embed_dim ** -0.5))

    def forward(self, text_tokens: torch.Tensor) -> torch.Tensor:
        B, _ = text_tokens.shape
        x = self.token_embedding(text_tokens) + self.positional_embedding
        x = self.ln_final(self.transformer(x))
        eot_idx = text_tokens.argmax(dim=-1)
        feat = x[torch.arange(B, device=x.device), eot_idx] @ self.text_projection
        return F.normalize(feat, p=2, dim=-1)


class CLIPModel(nn.Module):
    """
    Legacy uninitialized CLIP stub retained ONLY for isolated software unit tests.
    Tagged `weights_status = 'uninitialized_random_test_only'`.
    Use `load_clip_model(pretrained=True)` or `PretrainedCLIPModel` for real inference.
    """

    def __init__(self, embed_dim: int = 512):
        super().__init__()
        self.visual = CLIPVisionTransformer(embed_dim=768, out_dim=embed_dim)
        self.text = CLIPTextTransformer(embed_dim=embed_dim, out_dim=embed_dim)
        self.tokenizer = SimpleCLIPTokenizer()
        self.logit_scale = nn.Parameter(torch.ones([]) * 4.6052)
        self.pretrained = False
        self.weights_status = "uninitialized_random_test_only"
        self.model_id = "uninitialized_random_test_only"
        self.revision = "none"
        self.checkpoint_sha256 = "none"
        self.embed_dim = embed_dim

    def get_provenance(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "upstream_class": "vista_vlm.models.backbones.clip_vision.CLIPModel",
            "tokenizer_class": "SimpleCLIPTokenizer",
            "revision": self.revision,
            "checkpoint_sha256": self.checkpoint_sha256,
            "sha256_verified": False,
            "weights_status": self.weights_status,
            "source_mode": "random_init_test_only",
            "embed_dim": self.embed_dim,
        }

    def encode_image(
        self,
        image: torch.Tensor,
        return_patches: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        return self.visual(image, return_patches=return_patches)

    def encode_text(self, texts: List[str]) -> torch.Tensor:
        tokens = self.tokenizer(texts).to(next(self.parameters()).device)
        return self.text(tokens)

    def compute_similarity(self, image_features: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
        return image_features @ text_features.T


def load_clip_model(
    *,
    pretrained: bool = True,
    model_id: str = "openai/clip-vit-base-patch16",
    revision: Optional[str] = None,
    local_checkpoint_path: Optional[str] = None,
    offline_only: bool = True,
    expected_sha256: Optional[str] = None,
    embed_dim: int = 512,
) -> Union[PretrainedCLIPModel, CLIPModel]:
    """Unified CLIP factory — refuses silent fallback to random weights when pretrained=True."""
    if pretrained:
        return PretrainedCLIPModel(
            model_id=model_id,
            revision=revision,
            local_checkpoint_path=local_checkpoint_path,
            offline_only=offline_only,
            expected_sha256=expected_sha256,
        )
    logger.warning(
        "Initializing RANDOM UNTRAINED CLIP stub (`pretrained=False`). "
        "Tagged as 'uninitialized_random_test_only' — NOT valid for V7.4 multimodal claims."
    )
    return CLIPModel(embed_dim=embed_dim)
