"""
VISTA-VLM V7.4 Multimodal Vision-Language Verifier.
===================================================
Uses an authentic, SHA-256-verified pretrained CLIP ViT-B/16 model
(`openai/clip-vit-base-patch16`) to perform genuine zero-shot image-text
verification, defect ranking, and evidence-grounded explanations.

Key V7.4 Upgrades:
  1. Lazy loading: zero memory/latency overhead when CLIP verification is disabled
     or no anomalous ROIs are triggered.
  2. Independent configurability: main DINOv2 anomaly detector operates even when
     CLIP weights are unavailable or disabled.
  3. Authentic pretrained weights default (`pretrained=True`); NO silent random fallback.
  4. Cosine similarities are NEVER presented as calibrated probabilities.
  5. Full industrial defect taxonomy (11 standard descriptions) + custom prompts.
  6. Provenance metadata attached to every verification output.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

from vista_vlm.models.backbones.clip_vision import (
    CLIPModel,
    PretrainedCLIPModel,
    PretrainedCLIPWeightsError,
    load_clip_model,
)
from vista_vlm.utils.logger import setup_logger

logger = setup_logger("vista_vlm.language_verifier")

INDUSTRIAL_DEFECT_PROMPTS: List[Tuple[str, str]] = [
    ("normal_product", "a photo of a normal, clean, flawless {category} with no defects"),
    ("surface_scratch", "a close-up photo of a {category} with a surface scratch or scrape"),
    ("crack", "a close-up photo of a {category} with a crack or hairline fracture"),
    ("missing_component", "a photo of a {category} with a missing component or missing part"),
    ("contamination", "a photo of a {category} with contamination, dirt, or residue"),
    ("deformation", "a photo of a {category} with deformation, bending, or warping"),
    ("discoloration", "a photo of a {category} with discoloration, stain, or uneven color"),
    ("incorrect_assembly", "a photo of a {category} with incorrect assembly or misaligned part"),
    ("broken_structure", "a photo of a {category} with broken structure or shattered surface"),
    ("foreign_material", "a photo of a {category} with foreign material or debris attached"),
    ("structural_defect", "a photo of a {category} with a visible structural defect or dent"),
]


class LanguageVerifier(nn.Module):
    """
    Multimodal Vision-Language Verifier (V7.4).
    Supports lazy initialization, official pretrained CLIP verification,
    strict provenance tracking, and honest cosine-similarity reporting.
    """

    def __init__(
        self,
        embed_dim: int = 512,
        roi_threshold: float = 0.45,
        min_box_area: int = 80,
        box_padding: float = 0.15,
        ambiguity_margin: float = 0.03,
        min_confidence: float = 0.18,
        *,
        enabled: bool = True,
        pretrained: bool = True,
        lazy_load: bool = True,
        model_id: str = "openai/clip-vit-base-patch16",
        revision: Optional[str] = None,
        local_checkpoint_path: Optional[str] = None,
        offline_only: bool = True,
        allow_unavailable: bool = False,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.roi_threshold = roi_threshold
        self.min_box_area = min_box_area
        self.box_padding = box_padding
        self.ambiguity_margin = ambiguity_margin
        self.min_confidence = min_confidence

        self.enabled = bool(enabled)
        self.pretrained = bool(pretrained)
        self.lazy_load = bool(lazy_load)
        self.model_id = model_id
        self.revision = revision
        self.local_checkpoint_path = local_checkpoint_path
        self.offline_only = bool(offline_only)
        self.allow_unavailable = bool(allow_unavailable)

        self._clip: Optional[Union[PretrainedCLIPModel, CLIPModel]] = None
        self._load_error: Optional[str] = None
        self._text_cache: Dict[str, torch.Tensor] = {}
        self._prompt_cache: Dict[str, List[Tuple[str, str]]] = {}

        if self.enabled and not self.lazy_load:
            self.ensure_loaded()

    @property
    def clip(self) -> Optional[Union[PretrainedCLIPModel, CLIPModel]]:
        if self.enabled and self._clip is None and self._load_error is None:
            self.ensure_loaded()
        return self._clip

    @property
    def is_loaded(self) -> bool:
        return self._clip is not None

    @property
    def weights_status(self) -> str:
        if not self.enabled:
            return "disabled"
        if self._clip is not None:
            return getattr(self._clip, "weights_status", "unknown")
        if self._load_error is not None:
            return "unavailable"
        return "lazy_unloaded"

    def get_provenance(self) -> Dict[str, Any]:
        if self._clip is not None and hasattr(self._clip, "get_provenance"):
            prov = dict(self._clip.get_provenance())
            prov["enabled"] = self.enabled
            prov["loaded"] = True
            return prov
        return {
            "enabled": self.enabled,
            "loaded": False,
            "model_id": self.model_id if self.pretrained else "uninitialized_random_test_only",
            "weights_status": self.weights_status,
            "error": self._load_error,
        }

    def ensure_loaded(self, device: str = "cpu") -> bool:
        if not self.enabled:
            return False
        if self._clip is not None:
            return True
        try:
            clip_mod = load_clip_model(
                pretrained=self.pretrained,
                model_id=self.model_id,
                revision=self.revision,
                local_checkpoint_path=self.local_checkpoint_path,
                offline_only=self.offline_only,
                embed_dim=self.embed_dim,
            )
            clip_mod.to(device)
            clip_mod.eval()
            self._clip = clip_mod
            self._load_error = None
            return True
        except PretrainedCLIPWeightsError as exc:
            self._load_error = str(exc)
            if self.allow_unavailable:
                logger.warning(f"CLIP verifier unavailable (gracefully disabled): {exc}")
                return False
            raise

    def extract_rois(
        self,
        anomaly_map: np.ndarray,
        image_shape: Tuple[int, int],
    ) -> List[Dict[str, Any]]:
        H, W = image_shape
        binary_mask = (anomaly_map > self.roi_threshold).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rois: List[Dict[str, Any]] = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_box_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            pad_x = int(w * self.box_padding)
            pad_y = int(h * self.box_padding)
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(W, x + w + pad_x)
            y2 = min(H, y + h + pad_y)
            if x2 <= x1 or y2 <= y1:
                continue

            roi_map = anomaly_map[y1:y2, x1:x2]
            mean_val = float(roi_map.mean()) if roi_map.size > 0 else 0.0
            max_val = float(roi_map.max()) if roi_map.size > 0 else 0.0

            rois.append({
                "box": [x1, y1, x2, y2],
                "area": int(area),
                "mean_score": round(mean_val, 4),
                "max_score": round(max_val, 4),
            })

        rois.sort(key=lambda r: r["mean_score"], reverse=True)
        return rois

    def get_candidate_prompts(
        self,
        category: str,
        custom_candidates: Optional[List[str]] = None,
    ) -> List[Tuple[str, str]]:
        if custom_candidates:
            return [(c, f"a photo of a {category} with {c}") for c in custom_candidates]

        cat_lower = category.lower()
        prompts = [(lbl, tmpl.format(category=category)) for lbl, tmpl in INDUSTRIAL_DEFECT_PROMPTS]
        if "pcb" in cat_lower:
            prompts.extend([
                ("bent_pin", f"a macro photo of a {category} with a bent or broken pin"),
                ("solder_bridge", f"a macro photo of a {category} with a solder bridge or short"),
            ])
        return prompts

    def get_or_create_text_embeddings(
        self,
        category: str,
        custom_candidates: Optional[List[str]] = None,
        device: str = "cpu",
    ) -> Tuple[torch.Tensor, List[str], List[str]]:
        if not self.ensure_loaded(device=device):
            raise PretrainedCLIPWeightsError(
                f"CLIP verifier unavailable (status={self.weights_status}): {self._load_error}"
            )
        assert self._clip is not None

        cache_key = f"{category}_{','.join(custom_candidates) if custom_candidates else 'default'}"
        if cache_key in self._text_cache:
            candidates = self._prompt_cache[cache_key]
            labels = [c[0] for c in candidates]
            prompts = [c[1] for c in candidates]
            return self._text_cache[cache_key].to(device), labels, prompts

        candidates = self.get_candidate_prompts(category, custom_candidates)
        labels = [c[0] for c in candidates]
        prompts = [c[1] for c in candidates]

        self._clip.to(device)
        with torch.inference_mode():
            text_features = self._clip.encode_text(prompts).to(device)

        self._text_cache[cache_key] = text_features.cpu()
        self._prompt_cache[cache_key] = candidates
        return text_features, labels, prompts

    def match_image_text(
        self,
        image: Union[np.ndarray, Image.Image],
        prompts: List[Tuple[str, str]],
        device: str = "cpu",
    ) -> Dict[str, Any]:
        if not self.ensure_loaded(device=device):
            return {
                "verification_status": "UNAVAILABLE",
                "reason": self._load_error or "CLIP verifier disabled.",
                "provenance": self.get_provenance(),
                "rankings": [],
            }
        assert self._clip is not None

        labels = [p[0] for p in prompts]
        texts = [p[1] for p in prompts]
        pil_img = Image.fromarray(image.astype(np.uint8)).convert("RGB") if isinstance(image, np.ndarray) else image.convert("RGB")

        self._clip.to(device)
        with torch.inference_mode():
            txt_feats = self._clip.encode_text(texts).to(device)
            if isinstance(self._clip, PretrainedCLIPModel):
                img_feats = self._clip.encode_image(pil_img).to(device)
            else:
                arr = cv2.resize(np.array(pil_img), (224, 224), interpolation=cv2.INTER_CUBIC)
                t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
                std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
                img_feats = self._clip.encode_image(((t - mean) / std).to(device))
            sims = self._clip.compute_similarity(img_feats, txt_feats).squeeze(0).cpu().numpy()

        order = np.argsort(sims)[::-1]
        top1_score = float(sims[order[0]])
        top2_score = float(sims[order[1]]) if len(order) > 1 else top1_score
        margin = top1_score - top2_score
        is_ambiguous = (margin < self.ambiguity_margin) or (top1_score < self.min_confidence)

        return {
            "verification_status": "VERIFIED" if self.weights_status == "pretrained_verified" else "TEST_ONLY_RANDOM_STUB",
            "metric_type": "cosine_similarity_not_probability",
            "top_label": labels[int(order[0])] if not is_ambiguous else "ambiguous_match",
            "raw_top_label": labels[int(order[0])],
            "top_similarity": round(top1_score, 4),
            "second_similarity": round(top2_score, 4),
            "similarity_margin": round(margin, 4),
            "is_ambiguous": bool(is_ambiguous),
            "rankings": [
                {"label": labels[int(i)], "cosine_similarity": round(float(sims[i]), 4), "prompt": texts[int(i)]}
                for i in order
            ],
            "provenance": self.get_provenance(),
        }

    def verify_rois(
        self,
        image_np: np.ndarray,
        rois: List[Dict[str, Any]],
        category: str,
        custom_candidates: Optional[List[str]] = None,
        device: str = "cpu",
    ) -> List[Dict[str, Any]]:
        if not rois or not self.enabled:
            return []
        if not self.ensure_loaded(device=device):
            return []
        assert self._clip is not None

        text_features, labels, prompts = self.get_or_create_text_embeddings(
            category, custom_candidates, device=device
        )
        verified_findings: List[Dict[str, Any]] = []
        v_status = self.weights_status

        for roi in rois:
            x1, y1, x2, y2 = roi["box"]
            crop = image_np[y1:y2, x1:x2]
            if crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 4:
                continue

            self._clip.to(device)
            with torch.inference_mode():
                if isinstance(self._clip, PretrainedCLIPModel):
                    crop_features = self._clip.encode_image(crop).to(device)
                else:
                    crop_resized = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_CUBIC)
                    crop_tensor = torch.from_numpy(crop_resized).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
                    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
                    crop_features = self._clip.encode_image(((crop_tensor - mean) / std).to(device))
                scores = self._clip.compute_similarity(crop_features, text_features).squeeze(0).cpu().numpy()

            ranked_indices = np.argsort(scores)[::-1]
            top1_idx = int(ranked_indices[0])
            top2_idx = int(ranked_indices[1]) if len(ranked_indices) > 1 else top1_idx
            top1_score = float(scores[top1_idx])
            top2_score = float(scores[top2_idx])
            margin = top1_score - top2_score

            is_ambiguous = (margin < self.ambiguity_margin) or (top1_score < self.min_confidence)
            top_label = labels[top1_idx] if not is_ambiguous else "unidentified_or_ambiguous_defect"

            verified_findings.append({
                "box": [x1, y1, x2, y2],
                "area": roi["area"],
                "spatial_anomaly_score": roi["mean_score"],
                "top_defect_label": top_label,
                "top_similarity_score": round(top1_score, 4),
                "confidence_margin": round(margin, 4),
                "is_ambiguous": bool(is_ambiguous),
                "metric_type": "cosine_similarity_not_probability",
                "verification_weights_status": v_status,
                "candidate_rankings": [
                    {"label": labels[int(idx)], "score": round(float(scores[idx]), 4), "prompt": prompts[int(idx)]}
                    for idx in ranked_indices[:5]
                ],
            })

        return verified_findings

    def generate_grounded_explanation(
        self,
        is_anomaly: bool,
        image_score: float,
        calibrated_threshold: Optional[float],
        findings: List[Dict[str, Any]],
        category: str,
        is_ood: bool = False,
        in_uncertainty_band: bool = False,
    ) -> str:
        thresh_str = f"{calibrated_threshold:.3f}" if calibrated_threshold is not None else "uncalibrated"

        if is_ood:
            return (
                f"Out-of-Distribution warning: Input visual signature deviates from reference '{category}' "
                "distribution. Autonomous classification aborted; human review required."
            )

        if not is_anomaly:
            if in_uncertainty_band:
                return (
                    f"Score below threshold ({image_score:.3f} <= {thresh_str}), but within selective "
                    "uncertainty band. Operator review recommended."
                )
            return (
                f"Nominal advisory finding: '{category}' anomaly score {image_score:.3f} is below "
                f"threshold {thresh_str}. No distinct anomaly region exceeded ROI threshold."
            )

        if not findings:
            clip_note = ""
            if not self.enabled:
                clip_note = " (Multimodal CLIP verification disabled.)"
            elif self.weights_status == "unavailable":
                clip_note = " (Multimodal CLIP verification unavailable.)"
            return (
                f"Anomaly detected: Image anomaly score ({image_score:.3f}) exceeds threshold ({thresh_str}), "
                f"but no contiguous ROI contour met localization threshold.{clip_note}"
            )

        num_defects = len(findings)
        primary = findings[0]
        label = primary["top_defect_label"].replace("_", " ")
        margin = primary["confidence_margin"]
        box = primary["box"]
        ws = primary.get("verification_weights_status", self.weights_status)
        if ws == "pretrained_verified":
            src_tag = f"CLIP ViT-B/16 cosine similarity: {primary['top_similarity_score']:.3f} [not a probability]"
        else:
            src_tag = f"TEST-ONLY unverified stub similarity: {primary['top_similarity_score']:.3f}"

        if primary["is_ambiguous"]:
            return (
                f"Anomaly detected: {num_defects} anomalous region(s) identified (score: {image_score:.3f} > {thresh_str}). "
                f"Primary region [{box[0]}, {box[1]}, {box[2]}, {box[3]}] is semantically ambiguous "
                f"(margin: {margin:.3f} < {self.ambiguity_margin:.2f}; {src_tag}). Escalated for human review."
            )

        return (
            f"Defect flagged: {num_defects} anomalous region(s) on '{category}' (score: {image_score:.3f} > {thresh_str}). "
            f"Primary region [{box[0]}, {box[1]}, {box[2]}, {box[3]}] matched '{label}' "
            f"({src_tag}, margin: {margin:.3f}). Advisory result only."
        )
