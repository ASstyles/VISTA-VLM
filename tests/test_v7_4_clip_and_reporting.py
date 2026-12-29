import json
import numpy as np
import pytest
from PIL import Image

from vista_vlm.evaluation.reporting import (
    compute_category_stratified_bootstrap,
    compute_paired_model_comparison,
    compute_pooled_metrics_explicit,
    evaluate_gates_from_evidence,
    validate_experiment_artifact,
)
from vista_vlm.models.backbones.clip_vision import PretrainedCLIPModel, PretrainedCLIPWeightsError
from vista_vlm.models.language_verifier import LanguageVerifier


def test_hierarchical_bootstrap_does_not_conflate_pooled_with_macro():
    # Two categories with identical perfect intra-category AUROC=1.0,
    # but shifted score offsets so pooled AUROC drops severely.
    per_cat = {
        "cat_a": {"y_true": [0, 0, 0, 0, 1, 1, 1, 1], "y_scores": [0.1, 0.12, 0.14, 0.16, 0.20, 0.22, 0.24, 0.26]},
        "cat_b": {"y_true": [0, 0, 0, 0, 1, 1, 1, 1], "y_scores": [0.7, 0.72, 0.74, 0.76, 0.80, 0.82, 0.84, 0.86]},
    }
    macro_ci = compute_category_stratified_bootstrap(per_cat, n_bootstraps=200, seed=42)
    pooled = compute_pooled_metrics_explicit(per_cat)

    assert macro_ci["macro_auroc"]["point"] == 1.0
    assert macro_ci["macro_auroc"]["ci_lower"] == 1.0
    assert pooled["pooled_image_auroc"] < 0.80
    assert pooled["metric_scope"] == "pooled_cross_category_diagnostic_only"


def test_paired_model_comparison_stats():
    per_cat = {}
    for i in range(6):
        yt = [0, 0, 0, 0, 1, 1, 1, 1]
        per_cat[f"cat_{i}"] = {
            "ModelA": {"image_level": {"auroc": 0.95}, "pixel_level": {"pixel_auroc": 0.98, "iou": 0.5}, "raw_scores": {"y_true": yt, "y_scores": [0.1, 0.2, 0.1, 0.3, 0.8, 0.9, 0.7, 0.85]}},
            "ModelB": {"image_level": {"auroc": 0.80}, "pixel_level": {"pixel_auroc": 0.92, "iou": 0.3}, "raw_scores": {"y_true": yt, "y_scores": [0.2, 0.5, 0.3, 0.4, 0.6, 0.4, 0.7, 0.55]}},
        }
    cmp_res = compute_paired_model_comparison(per_cat, "ModelA", "ModelB", n_bootstraps=200, seed=42)
    assert cmp_res["n_categories"] == 6
    assert cmp_res["win_tie_loss_image_auroc"]["wins"] == 6
    assert cmp_res["macro_image_auroc_delta"] == pytest.approx(0.15, abs=1e-4)
    assert cmp_res["wilcoxon_p_value_image_auroc"] is not None


def test_validate_artifact_rejects_empty_results():
    bad = {
        "metadata": {},
        "tracks": {"track_1_in_domain": {"per_category": {}, "macro_metrics": {}}},
    }
    valid, errors = validate_experiment_artifact(bad)
    assert not valid
    assert any("EMPTY_PER_CATEGORY" in e for e in errors)
    assert any("EMPTY_MACRO_METRICS" in e for e in errors)


def test_gate_b_partial_not_blocked_when_real_data_evaluated():
    macro = {
        "image_auroc": {"mean": 0.90},
        "pixel_auroc": {"mean": 0.98},
        "aupro": {"mean": 0.94},
        "iou": {"mean": 0.20},
        "dice": {"mean": 0.32},
        "false_alarm_rate": {"mean": 0.10},
    }
    gates = evaluate_gates_from_evidence(
        macro_metrics=macro,
        real_data_available=True,
        dataset_audit_status="PARTIAL",
        dataset_audit_reason="VisA verified; MVTec/BTAD/MPDD absent.",
        categories_evaluated=3,
        expected_full_categories=12,
        gate_a_status="NOT_RUN",
        latency_p95_ms=500.0,
        latency_device="cpu",
    )
    assert gates["Gate_B_Real_Dataset_Validation"]["status"] == "PARTIAL"
    assert gates["Gate_C_Detection_Localization"]["status"] == "FAIL"
    assert gates["Gate_E_Inference_Latency"]["status"] == "FAIL"
    assert gates["Gate_G_Functional_Safety"]["status"] == "RESTRICTED_ADVISORY_ONLY"


def test_clip_rejects_corrupted_local_snapshot(tmp_path):
    bad_dir = tmp_path / "bad_clip"
    bad_dir.mkdir()
    (bad_dir / "config.json").write_text(json.dumps({
        "architectures": ["CLIPModel"],
        "projection_dim": 512,
        "vision_config": {"hidden_size": 768, "patch_size": 16, "image_size": 224},
        "text_config": {"hidden_size": 512},
    }))
    (bad_dir / "pytorch_model.bin").write_bytes(b"corrupted weights")
    with pytest.raises(PretrainedCLIPWeightsError, match="SHA-256 integrity verification FAILED"):
        PretrainedCLIPModel(local_checkpoint_path=str(bad_dir))


def test_clip_rejects_incompatible_config(tmp_path):
    bad_dir = tmp_path / "bad_cfg"
    bad_dir.mkdir()
    (bad_dir / "config.json").write_text(json.dumps({"architectures": ["WrongModel"]}))
    (bad_dir / "pytorch_model.bin").write_bytes(b"dummy")
    with pytest.raises(PretrainedCLIPWeightsError, match="Incompatible CLIP checkpoint architecture"):
        PretrainedCLIPModel(local_checkpoint_path=str(bad_dir))


def test_pretrained_clip_real_matching_if_cached():
    try:
        lv = LanguageVerifier(pretrained=True, lazy_load=False, offline_only=True)
    except PretrainedCLIPWeightsError:
        pytest.skip("openai/clip-vit-base-patch16 not cached locally")
    assert lv.weights_status == "pretrained_verified"
    red = Image.fromarray(np.full((224, 224, 3), [240, 20, 20], dtype=np.uint8))
    res = lv.match_image_text(red, [("red", "a solid red square"), ("blue", "a solid blue square"), ("cat", "a photo of a cat")])
    assert res["verification_status"] == "VERIFIED"
    assert res["metric_type"] == "cosine_similarity_not_probability"
    assert res["raw_top_label"] == "red"
    assert res["provenance"]["sha256_verified"] is True
