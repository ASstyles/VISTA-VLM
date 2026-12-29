"""
VISTA-VLM V7.3 Research Provenance & Reproducibility Tests.
===========================================================
"""

from __future__ import annotations

import pytest

from vista_vlm.utils.provenance import (
    REQUIRED_PROVENANCE_FIELDS,
    build_provenance_metadata,
    validate_provenance_record,
)


def test_provenance_contains_all_required_fields(tmp_path):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("seed: 42\n", encoding="utf-8")
    man = tmp_path / "manifest.json"
    man.write_text("{}", encoding="utf-8")
    ckpt = tmp_path / "model.pth"
    ckpt.write_bytes(b"weights-bytes")

    rec = build_provenance_metadata(
        experiment_prefix="unit",
        backbone_info={
            "model_id": "facebook/dinov2-small",
            "revision": "ed25f3a31f01632728cabb09d1542f84ab7b0056",
            "checkpoint_sha256": "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1",
            "weights_status": "pretrained_verified",
        },
        dataset_provenance="real_public_dataset",
        dataset_manifest_path=str(man),
        config_path=str(cfg),
        model_checkpoint_path=str(ckpt),
        seed=42,
        epochs_budget=5,
        epochs_completed=3,
        device="cpu",
        hardware_summary="test-cpu",
        reproduce_command="python scripts/run_v7_3_qualification.py",
        allow_dirty=True,
    )
    for f in REQUIRED_PROVENANCE_FIELDS:
        assert f in rec, f"Missing required provenance field: {f}"

    ok, errs = validate_provenance_record(
        rec,
        require_pretrained=True,
        require_checkpoint_hash=True,
        file_hash_checks={"config_sha256": str(cfg), "model_checkpoint_sha256": str(ckpt)},
    )
    assert ok, f"Unexpected validation errors: {errs}"


def test_provenance_rejects_random_backbone_and_bad_hash():
    rec = build_provenance_metadata(
        experiment_prefix="unit",
        backbone_info={
            "model_id": "uninitialized_random_test_only",
            "revision": "none",
            "checkpoint_sha256": "none",
            "weights_status": "uninitialized_random_test_only",
        },
        dataset_provenance="procedural_synthetic_benchmark_fixture",
        seed=42,
        allow_dirty=True,
    )
    ok, errs = validate_provenance_record(rec, require_pretrained=True, require_checkpoint_hash=True)
    assert not ok
    assert any("INVALID_BACKBONE_STATUS" in e for e in errs)
    assert any("INVALID_CHECKPOINT_HASH" in e for e in errs)


def test_provenance_rejects_dirty_when_clean_required(monkeypatch):
    monkeypatch.setattr("vista_vlm.utils.provenance.is_git_dirty", lambda: True)
    with pytest.raises(RuntimeError, match="dirty Git working tree"):
        build_provenance_metadata(
            dataset_provenance="real_public_dataset",
            allow_dirty=False,
        )
