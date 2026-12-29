"""
V7.2 Dataset Provenance, Protocol Separation & CSV Validation Tests.
"""

import os
import pytest
from PIL import Image

from scripts.acquire_datasets import verify_dataset_presence, audit_all_datasets
from vista_vlm.data.mvtec import MVTecDataset
from vista_vlm.data.visa import VisADataset


def _save_rgb(path: str, size=(64, 64), color=(120, 120, 120)):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", size, color).save(path)


def _save_mask(path: str, size=(64, 64)):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("L", size, 255).save(path)


def test_acquire_audit_reports_expected_category_counts():
    summary = audit_all_datasets()
    assert summary["datasets"]["mvtec"]["expected_category_count"] == 15
    assert summary["datasets"]["visa"]["expected_category_count"] == 12
    assert summary["datasets"]["btad"]["expected_category_count"] == 3
    assert summary["datasets"]["mpdd"]["expected_category_count"] == 6
    # Gate B is BLOCKED when no real datasets exist, PARTIAL when a subset (e.g. VisA) is mounted,
    # and PASSED only when all four official datasets are mounted and verified.
    rep = verify_dataset_presence("mvtec")
    assert rep["commercial_use_permitted"] is False
    if not rep["is_complete"]:
        expected = "PARTIAL" if summary.get("any_real_dataset_mounted") else "BLOCKED"
        assert summary["gate_b_status"] == expected


def test_mvtec_official_and_multi_partition_protocols(tmp_path):
    cat_dir = tmp_path / "bottle"
    for i in range(40):
        _save_rgb(str(cat_dir / "train" / "good" / f"{i:03d}.png"), color=(i, 100, 100))
    for i in range(10):
        _save_rgb(str(cat_dir / "test" / "good" / f"{i:03d}.png"), color=(200, i, 100))
    for i in range(10):
        _save_rgb(str(cat_dir / "test" / "broken" / f"{i:03d}.png"), color=(50, 50, i))
        _save_mask(str(cat_dir / "ground_truth" / "broken" / f"{i:03d}_mask.png"))

    # Official mode preserves 100% train/good and 100% test/*
    tr_off = MVTecDataset(str(tmp_path), "bottle", split="train", protocol="official", image_size=112)
    te_off = MVTecDataset(str(tmp_path), "bottle", split="test", protocol="official", image_size=112)
    cal_off = MVTecDataset(str(tmp_path), "bottle", split="val_calibration", protocol="official", image_size=112)
    assert len(tr_off) == 40
    assert len(te_off) == 20
    assert len(cal_off) == 0

    # 6-partition mode yields strictly disjoint splits across all 6 partitions
    splits = ["train", "val_calibration", "val_selection", "val_tuning", "val_risk_audit", "test"]
    sets = {}
    for sp in splits:
        ds = MVTecDataset(str(tmp_path), "bottle", split=sp, protocol="6partition", image_size=112)
        sets[sp] = set(ds.image_paths)
        assert len(ds) > 0, f"Split {sp} unexpectedly empty"
    for i, s1 in enumerate(splits):
        for s2 in splits[i + 1:]:
            assert not sets[s1].intersection(sets[s2]), f"Overlap between {s1} and {s2}"

    # Invalid protocol rejected
    with pytest.raises(ValueError, match="Unsupported MVTec protocol"):
        MVTecDataset(str(tmp_path), "bottle", split="train", protocol="bogus")


def test_visa_csv_rejects_malformed_metadata(tmp_path):
    img_good = tmp_path / "candle" / "Data" / "Images" / "Normal" / "000.png"
    img_bad = tmp_path / "candle" / "Data" / "Images" / "Anomaly" / "001.png"
    _save_rgb(str(img_good))
    _save_rgb(str(img_bad))

    # 1. Missing image reference
    csv1 = tmp_path / "bad_missing.csv"
    csv1.write_text("object,split,label,image,mask\ncandle,train,normal,missing.png,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="image not found"):
        VisADataset(str(tmp_path), "candle", split="train", split_csv_path=str(csv1))

    # 2. Invalid label value
    csv2 = tmp_path / "bad_label.csv"
    csv2.write_text(
        "object,split,label,image,mask\ncandle,test,maybe_bad,candle/Data/Images/Anomaly/001.png,\n",
        encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Invalid label"):
        VisADataset(str(tmp_path), "candle", split="test", split_csv_path=str(csv2))

    # 3. Anomaly placed in train split
    csv3 = tmp_path / "bad_train_anom.csv"
    csv3.write_text(
        "object,split,label,image,mask\ncandle,train,anomaly,candle/Data/Images/Anomaly/001.png,\n",
        encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Anomalous sample assigned to train"):
        VisADataset(str(tmp_path), "candle", split="train", split_csv_path=str(csv3))

    # 4. Invalid split name
    csv4 = tmp_path / "bad_split.csv"
    csv4.write_text(
        "object,split,label,image,mask\ncandle,holdout_x,normal,candle/Data/Images/Normal/000.png,\n",
        encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Invalid split"):
        VisADataset(str(tmp_path), "candle", split="train", split_csv_path=str(csv4))
