"""
VISTA-VLM V7.3 Pretrained DINOv2 Verification Test Suite.
=========================================================
Verifies all 14 requirements from Part 2.5:
  1. Correct DINOv2 ViT-S/14 architecture
  2. Official checkpoint identity (`facebook/dinov2-small`)
  3. Pinned upstream revision (`ed25f3a31f01632728cabb09d1542f84ab7b0056`)
  4. Cryptographic SHA-256 verification of `model.safetensors`
  5. Expected multi-scale tensor shapes at 518x518
  6. Zero missing required parameters
  7. Zero unexpected required parameters
  8. Frozen backbone parameters by default
  9. Correct intermediate block outputs (blocks 4, 8, 12)
 10. Stable finite feature values (no NaN/Inf)
 11. Deterministic inference in eval mode
 12. Checkpoint save/reload & mismatch fail-closed guard
 13. Offline cached loading (`offline_only=True`)
 14. Explicit failure on missing or corrupted weights (NO silent random fallback)
 15. Numerical parity against independent upstream `transformers.Dinov2Model` (eager)
"""

from __future__ import annotations

import json
import os
import shutil

import pytest
import torch
import torch.nn.functional as F

from vista_vlm.models.backbones.dinov2 import (
    DINOv2Backbone,
    OFFICIAL_DINOV2_SPECS,
    PretrainedDINOv2Backbone,
    PretrainedWeightsError,
    dinov2_vits14,
)
from vista_vlm.models.vista_model import ModelState, VISTAAnomalyModel


def _hf_cached_snapshot_available() -> bool:
    try:
        from huggingface_hub import hf_hub_download
        spec = OFFICIAL_DINOV2_SPECS["dinov2_vits14"]
        hf_hub_download(
            repo_id=spec["model_id"],
            filename="model.safetensors",
            revision=spec["revision"],
            local_files_only=True,
        )
        return True
    except Exception:
        return False


def test_random_fallback_explicit_tagging_only():
    """Random init must require explicit pretrained=False and carry test-only provenance tag."""
    m = dinov2_vits14(img_size=126, pretrained=False)
    assert isinstance(m, DINOv2Backbone)
    assert m.weights_status == "uninitialized_random_test_only"
    assert m.get_provenance()["weights_status"] == "uninitialized_random_test_only"


def test_legacy_custom_backbone_refuses_pretrained_flag():
    """Incompatible custom ViT must refuse pretrained=True rather than strict=False loading."""
    with pytest.raises(PretrainedWeightsError, match="LayerScale"):
        DINOv2Backbone(pretrained=True)


def test_missing_local_checkpoint_fails_closed(tmp_path):
    """Missing checkpoint directory must raise PretrainedWeightsError, never silent random."""
    missing_dir = str(tmp_path / "nonexistent_dinov2")
    with pytest.raises(PretrainedWeightsError, match="does not exist"):
        dinov2_vits14(pretrained=True, local_checkpoint_path=missing_dir)


def test_corrupted_safetensors_fails_sha256(tmp_path):
    """Corrupted weight file must be rejected by SHA-256 verification before loading."""
    spec = OFFICIAL_DINOV2_SPECS["dinov2_vits14"]
    fake_cfg = {
        "architectures": ["Dinov2Model"],
        "hidden_size": 384,
        "num_hidden_layers": 12,
        "num_attention_heads": 6,
        "patch_size": 14,
        "mlp_ratio": 4,
        "qkv_bias": True,
        "use_swiglu_ffn": False,
    }
    (tmp_path / "config.json").write_text(json.dumps(fake_cfg), encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"corrupted-not-a-valid-checkpoint")

    with pytest.raises(PretrainedWeightsError, match="SHA-256 integrity verification FAILED"):
        dinov2_vits14(
            pretrained=True,
            local_checkpoint_path=str(tmp_path),
            expected_sha256=spec["safetensors_sha256"],
        )


def test_incompatible_config_rejected(tmp_path):
    """A ViT with wrong hidden_size/depth/architecture must be rejected before weight loading."""
    bad_cfg = {
        "architectures": ["ViTModel"],
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "patch_size": 16,
        "mlp_ratio": 4,
        "qkv_bias": True,
        "use_swiglu_ffn": False,
    }
    (tmp_path / "config.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"dummy")

    with pytest.raises(PretrainedWeightsError, match="Incompatible DINOv2 checkpoint architecture"):
        dinov2_vits14(pretrained=True, local_checkpoint_path=str(tmp_path))


def test_checkpoint_rejects_random_vs_pretrained_status_mismatch(tmp_path):
    """Loading a random-stub checkpoint into a model with different weights_status must fail closed."""
    m_rand = VISTAAnomalyModel(image_size=126, pretrained=False, category="bottle")
    ckpt_path = str(tmp_path / "rand_v72.pth")
    m_rand.save_checkpoint(ckpt_path)

    # Simulate a model expecting pretrained_verified without downloading in offline test
    m_target = VISTAAnomalyModel(image_size=126, pretrained=False, category="bottle")
    m_target.backbone_weights_status = "pretrained_verified"
    with pytest.raises(ValueError, match="Backbone weights status mismatch"):
        m_target.load_checkpoint(ckpt_path)
    assert m_target.state == ModelState.INVALID


@pytest.mark.skipif(
    not _hf_cached_snapshot_available(),
    reason="Cached official facebook/dinov2-small snapshot not present locally for offline test.",
)
def test_pretrained_offline_load_provenance_and_reference_parity(tmp_path):
    """
    Full verification against cached official `facebook/dinov2-small` weights
    and direct numerical parity check against independent `transformers.Dinov2Model(eager)`.
    """
    from transformers import Dinov2Model

    spec = OFFICIAL_DINOV2_SPECS["dinov2_vits14"]
    backbone = dinov2_vits14(
        img_size=518,
        out_indices=[4, 8, 12],
        pretrained=True,
        offline_only=True,
        attn_implementation="sdpa",
    )
    assert isinstance(backbone, PretrainedDINOv2Backbone)
    prov = backbone.get_provenance()

    # Identity, revision, hash, strict loading
    assert prov["model_id"] == "facebook/dinov2-small"
    assert prov["revision"] == spec["revision"]
    assert prov["checkpoint_sha256"] == spec["safetensors_sha256"]
    assert prov["sha256_verified"] is True
    assert prov["weights_status"] == "pretrained_verified"
    assert prov["embed_dim"] == 384
    assert prov["depth"] == 12
    assert prov["num_heads"] == 6
    assert prov["patch_size"] == 14
    assert prov["loading_info"]["missing_keys"] == []
    assert prov["loading_info"]["unexpected_keys"] == []
    assert prov["loading_info"]["mismatched_keys"] == []
    assert prov["loading_info"]["error_msgs"] == []

    # Verify copy-based local_checkpoint_path loading works
    local_dir = tmp_path / "local_dinov2"
    local_dir.mkdir()
    shutil.copy2(os.path.join(backbone.snapshot_dir, "config.json"), local_dir / "config.json")
    shutil.copy2(os.path.join(backbone.snapshot_dir, "model.safetensors"), local_dir / "model.safetensors")
    local_bb = dinov2_vits14(img_size=518, pretrained=True, local_checkpoint_path=str(local_dir))
    assert local_bb.source_mode == "local_checkpoint_path"
    assert local_bb.sha256_verified is True

    # Default frozen state in VISTAAnomalyModel
    vista = VISTAAnomalyModel(image_size=518, pretrained=True, backbone_offline_only=True, freeze_backbone=True)
    assert vista.backbone_weights_status == "pretrained_verified"
    assert all(not p.requires_grad for p in vista.encoder.parameters())

    # Shapes, finiteness, determinism, and reference parity vs independent eager Dinov2Model
    ref_model = Dinov2Model.from_pretrained(
        backbone.snapshot_dir,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        attn_implementation="eager",
    ).eval()

    torch.manual_seed(0)
    x = torch.randn(1, 3, 518, 518)
    backbone.eval()
    with torch.inference_mode():
        out1 = backbone(x)
        out2 = backbone(x)
        ref_out = ref_model(pixel_values=x, output_hidden_states=True, return_dict=True)

    assert len(out1["patch_features"]) == 3
    assert len(out1["cls_features"]) == 3
    assert out1["global_cls"].shape == (1, 384)
    assert torch.isfinite(out1["global_cls"]).all()
    assert torch.equal(out1["global_cls"], out2["global_cls"])

    for i, blk_idx in enumerate([4, 8, 12]):
        pf = out1["patch_features"][i]
        cf = out1["cls_features"][i]
        assert pf.shape == (1, 384, 37, 37)
        assert cf.shape == (1, 384)
        assert torch.isfinite(pf).all() and torch.isfinite(cf).all()

        ref_h = ref_out.hidden_states[blk_idx]
        ref_cls = ref_h[:, 0]
        ref_patch = ref_h[:, 1:].transpose(1, 2).reshape(1, 384, 37, 37)

        cls_cos = float(F.cosine_similarity(cf, ref_cls, dim=-1).item())
        patch_cos = float(F.cosine_similarity(pf.flatten(), ref_patch.flatten(), dim=0).item())
        max_abs = float((pf - ref_patch).abs().max().item())
        assert cls_cos > 0.9999, f"Block {blk_idx} CLS cosine mismatch: {cls_cos}"
        assert patch_cos > 0.9999, f"Block {blk_idx} patch cosine mismatch: {patch_cos}"
        assert max_abs < 1e-3, f"Block {blk_idx} max abs error too high: {max_abs}"

    gcls_cos = float(F.cosine_similarity(out1["global_cls"], ref_out.last_hidden_state[:, 0], dim=-1).item())
    assert gcls_cos > 0.9999

    # Checkpoint save/reload roundtrip preserves pretrained provenance
    ckpt = str(tmp_path / "vista_pretrained.pth")
    vista.save_checkpoint(ckpt)
    reloaded = VISTAAnomalyModel(image_size=518, pretrained=True, backbone_offline_only=True)
    meta = reloaded.load_checkpoint(ckpt, strict=True)
    assert meta["backbone_weights_status"] == "pretrained_verified"
    assert meta["backbone_checkpoint_sha256"] == spec["safetensors_sha256"]
    assert meta["backbone_revision"] == spec["revision"]
