"""
VISTA-VLM V8.0 Regression Tests: Leakage Prevention, Three Tracks, Metrics & Provenance.
=======================================================================================
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from vista_vlm.data.common_schema import ImageSample
from vista_vlm.data.splits import (
    DataLeakageError,
    SplitGuard,
    deterministic_stratified_split,
    get_category_exposure_classification,
    validate_no_partition_leakage,
    validate_split_usage,
)
from vista_vlm.evaluation.metrics import (
    compute_aupro_score,
    compute_defect_size_metrics,
    compute_image_metrics,
    compute_pixel_metrics,
)
from vista_vlm.models.tracks import (
    PROMPT_SUITES,
    VISTAFullDetector,
    VISTAMemoryDetector,
    VISTAVerifySubsystem,
    extract_defect_regions,
    refine_binary_mask,
)
from vista_vlm.utils.provenance import REQUIRED_PROVENANCE_FIELDS, build_provenance_metadata


def _mk_sample(path: str, sid: str, split: str, cat: str = "candle") -> ImageSample:
    return ImageSample(
        image_path=path,
        mask_path=None,
        category=cat,
        split=split,
        is_anomaly=False,
        defect_type="normal",
        width=64,
        height=64,
        image_id=sid,
        split_protocol="unit_test",
    )


def test_leakage_guard_rejects_test_used_for_selection():
    for purpose in (
        "architecture_selection",
        "hyperparameter_selection",
        "layer_selection",
        "coreset_selection",
        "smoothing_selection",
        "prompt_selection",
        "calibration_fitting",
        "threshold_tuning",
        "fusion_weight_tuning",
        "selective_policy_tuning",
    ):
        with pytest.raises(DataLeakageError, match="TEST_SET_LEAKAGE_BLOCKED"):
            validate_split_usage("test", purpose)
        with pytest.raises(DataLeakageError, match="AUDIT_SET_LEAKAGE_BLOCKED"):
            validate_split_usage("val_risk_audit", purpose)


def test_split_guard_rejects_post_test_selection_and_overlap():
    guard = SplitGuard(experiment_id="leak_test")
    guard.register_partition("train", ["a", "b"])
    with pytest.raises(DataLeakageError, match="SAMPLE_ID_OVERLAP"):
        guard.register_partition("test", ["b", "c"])

    guard2 = SplitGuard(experiment_id="order_test")
    guard2.register_partition("val_select", ["s1"])
    guard2.register_partition("test", ["s2"])
    guard2.record_access("test", "final_evaluation")
    with pytest.raises(DataLeakageError, match="POST_TEST_SELECTION_BLOCKED"):
        guard2.record_access("val_select", "hyperparameter_selection")


def test_content_hash_overlap_detected_even_with_renamed_files(tmp_path):
    p1 = tmp_path / "train_001.png"
    p2 = tmp_path / "test_renamed.png"
    img = Image.fromarray(np.full((32, 32, 3), 137, dtype=np.uint8))
    img.save(p1)
    img.save(p2)

    parts = {
        "train": [_mk_sample(str(p1), "tr_1", "train")],
        "test": [_mk_sample(str(p2), "te_1", "test")],
    }
    with pytest.raises(DataLeakageError, match="CONTENT_HASH_OVERLAP"):
        validate_no_partition_leakage(parts, check_content_hash=True)


def test_deterministic_stratified_split_is_disjoint_and_seeded():
    items = [f"img_{i:04d}.png" for i in range(100)]
    r1 = deterministic_stratified_split(items, {"val_select": 0.2, "val_tuning": 0.2, "test": 0.6}, seed=42)
    r2 = deterministic_stratified_split(items, {"val_select": 0.2, "val_tuning": 0.2, "test": 0.6}, seed=42)
    assert r1 == r2
    all_out = r1["val_select"] + r1["val_tuning"] + r1["test"]
    assert len(all_out) == 100
    assert len(set(all_out)) == 100


def test_v74_exposure_disclosure_honest():
    for cat in ("candle", "capsules", "pcb1"):
        ex = get_category_exposure_classification("visa", cat)
        assert ex["previously_exposed"] is True
        assert ex["blind_holdout_eligible"] is False
    ex_other = get_category_exposure_classification("visa", "cashew")
    assert ex_other["previously_exposed"] is True
    assert ex_other["blind_holdout_eligible"] is False
    ex_new = get_category_exposure_classification("mvtec", "bottle")
    assert ex_new["previously_exposed"] is False
    assert ex_new["blind_holdout_eligible"] is True


def test_single_class_and_empty_mask_metrics_never_fake_one():
    im_m = compute_image_metrics(np.zeros(20, dtype=int), np.linspace(0, 1, 20))
    assert im_m["auroc"] is None
    assert im_m["average_precision"] is None
    assert im_m["single_class_undefined"] is True

    zero_masks = np.zeros((3, 32, 32), dtype=np.uint8)
    maps = np.random.RandomState(0).rand(3, 32, 32).astype(np.float32)
    px_m = compute_pixel_metrics(zero_masks, maps)
    assert px_m["pixel_auroc"] is None
    assert px_m["aupro"] is None
    assert compute_aupro_score(zero_masks, maps) is None

    dstrat = compute_defect_size_metrics(zero_masks, maps, threshold=0.5)
    assert dstrat["tiny (<0.1%)"]["region_count"] == 0
    assert dstrat["tiny (<0.1%)"]["recall"] is None
    assert dstrat["tiny (<0.1%)"]["mean_overlap"] is None


def test_defect_size_stratification_reports_all_fields():
    masks = np.zeros((1, 200, 200), dtype=np.uint8)
    maps = np.zeros((1, 200, 200), dtype=np.float32)
    # Tiny defect: 5x5 = 25 px / 40000 = 0.0625% (<0.1%)
    masks[0, 20:25, 20:25] = 1
    maps[0, 20:25, 20:25] = 0.9
    # Add a false-positive blob away from GT
    maps[0, 150:160, 150:160] = 0.9

    dstrat = compute_defect_size_metrics(masks, maps, threshold=0.5)
    tiny = dstrat["tiny (<0.1%)"]
    assert tiny["region_count"] == 1
    assert tiny["detection_recall"] == 1.0
    assert tiny["iou"] == pytest.approx(1.0, abs=1e-4)
    assert tiny["dice"] == pytest.approx(1.0, abs=1e-4)
    assert tiny["false_positive_regions_global"] == 1


def test_raw_pil_16bit_and_rgb_masks_preserved_in_base_dataset(tmp_path):
    from vista_vlm.data.base import BaseAnomalyDataset

    img_p = tmp_path / "img.png"
    mask_p = tmp_path / "mask16.png"
    Image.new("RGB", (64, 64), (100, 100, 100)).save(img_p)
    arr16 = np.zeros((64, 64), dtype=np.uint16)
    arr16[10:20, 10:20] = 1  # Classic I;16 mask where .convert('L') can drop low values!
    Image.fromarray(arr16).save(mask_p)

    s = ImageSample(
        image_path=str(img_p), mask_path=str(mask_p), category="c",
        split="test", is_anomaly=True, defect_type="crack",
        width=64, height=64, image_id="s1",
    )
    ds = BaseAnomalyDataset([s], image_size=64, is_training=False)
    item = ds[0]
    assert int(item["mask"].sum().item()) == 100


def test_track_a_and_track_b_and_track_c_contracts(tmp_path):
    # Track A (unit-test stub encoder strictly tagged test-only)
    from vista_vlm.models.backbones.dinov2 import dinov2_vits14
    stub_enc = dinov2_vits14(img_size=112, out_indices=[4, 8, 12], pretrained=False)
    ta = VISTAMemoryDetector(image_size=112, layers=(4, 8, 12), coreset_max_patches=32, device="cpu", encoder=stub_enc)
    tr_p = ta.extract_patches(torch.randn(2, 3, 112, 112))
    info = ta.fit_from_patch_tensors(tr_p, category="unit", seed=42)
    assert info["coreset_size"] == 32
    mb_path = tmp_path / "mem.pt"
    sha = ta.save_artifact(str(mb_path))
    assert len(sha) == 64
    maps = ta.score_patches(tr_p[:1])
    assert maps.shape == (1, 112, 112)
    cleaned = refine_binary_mask(maps[0] > 0.0, min_component_area=4)
    assert cleaned.shape == (112, 112)
    _ = extract_defect_regions(maps[0], threshold=0.0, min_area=4)

    # Track B (VISTA-Full with HighResRGBSkipEncoder + learnable gate)
    tb = VISTAFullDetector(image_size=112, coreset_max_patches=16, pretrained=False, use_highres_skip=True, learnable_fusion_gate=True)
    out = tb(torch.randn(1, 3, 112, 112), return_aux=True)
    assert out["anomaly_map"].shape == (1, 1, 112, 112)
    assert "uncertainty_disagreement" in out
    assert 0.0 < out["memory_gate"] < 1.0

    # Track C (prompt selection enforces val_select only)
    tc = VISTAVerifySubsystem(enabled=False)
    assert set(PROMPT_SUITES.keys()) >= {"ensemble_industrial_v8", "ensemble_winclip_v8"}
    with pytest.raises(DataLeakageError):
        tc.select_best_prompt_suite({"ensemble_industrial_v8": 0.8}, source_partition="test")
    chosen = tc.select_best_prompt_suite({"a": 0.6, "b": 0.85}, source_partition="val_select")
    assert chosen == "b"


def test_v8_provenance_includes_artifact_type_and_memory_bank_hash():
    rec = build_provenance_metadata(
        experiment_prefix="v8_unit",
        artifact_type="non_parametric_memory_bank",
        memory_bank_sha256="a" * 64,
        dataset_provenance="real_public_dataset",
        seed=42,
        allow_dirty=True,
    )
    for f in REQUIRED_PROVENANCE_FIELDS:
        assert f in rec
    assert rec["artifact_type"] == "non_parametric_memory_bank"
    assert rec["memory_bank_sha256"] == "a" * 64
    assert "software_versions" in rec
