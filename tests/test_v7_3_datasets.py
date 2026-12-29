"""
VISTA-VLM V7.3 Dataset Acquisition & Deep Integrity Tests.
============================================================
"""

from __future__ import annotations

import json
import os
import zipfile

import numpy as np
from PIL import Image
import pytest

from scripts.acquire_datasets import (
    DATASET_CATALOG,
    _safe_extract_zip,
    check_disk_space,
    deep_integrity_scan,
    verify_dataset_presence,
    write_acquisition_manifest,
)


def test_mpdd_name_and_catalog_honesty():
    """MPDD must be accurately named Metal Parts Defect Dataset, not Mobile Phone."""
    assert DATASET_CATALOG["mpdd"]["name"] == "Metal Parts Defect Dataset (MPDD)"
    assert DATASET_CATALOG["mvtec"]["url"] is None  # old 404 link removed
    assert DATASET_CATALOG["visa"]["url"].startswith("https://amazon-visual-anomaly.s3")
    assert DATASET_CATALOG["btad"]["url"] is None


def test_disk_space_check(tmp_path):
    res = check_disk_space(str(tmp_path), required_bytes=1024)
    assert res["free_bytes"] > 0
    assert res["sufficient"] is True


def test_safe_extract_zip_blocks_traversal(tmp_path):
    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as z:
        z.writestr("../escape.txt", "pwned")
    dest = tmp_path / "out"
    dest.mkdir()
    with pytest.raises(RuntimeError, match="path traversal blocked"):
        _safe_extract_zip(str(bad_zip), str(dest))


def test_deep_integrity_scan_detects_corruption_and_duplicates(tmp_path):
    root = tmp_path / "visa"
    norm_dir = root / "candle" / "Data" / "Images" / "Normal"
    anom_dir = root / "candle" / "Data" / "Images" / "Anomaly"
    mask_dir = root / "candle" / "Data" / "Masks" / "Anomaly"
    norm_dir.mkdir(parents=True)
    anom_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)

    arr = np.full((32, 32, 3), 120, dtype=np.uint8)
    Image.fromarray(arr).save(norm_dir / "000.png")
    Image.fromarray(arr).save(norm_dir / "001_dup.png")  # exact duplicate
    (norm_dir / "002_corrupt.png").write_bytes(b"not-a-png")
    Image.fromarray(arr).save(anom_dir / "010.png")  # missing mask

    scan = deep_integrity_scan(str(root), "visa")
    assert scan["integrity_ok"] is False
    assert len(scan["broken_images"]) == 1
    assert len(scan["missing_anomaly_masks"]) == 1
    assert scan["duplicate_file_groups"] == 1

    # Manifest writes cleanly and records schema
    mpath = write_acquisition_manifest("visa", str(root), deep_scan=scan, output_dir=str(tmp_path / "manifests"))
    assert os.path.isfile(mpath)
    data = json.load(open(mpath, encoding="utf-8"))
    assert data["dataset_name"] == "visa"
    assert data["is_real"] is False  # only 1 of 12 categories present
    assert "license" in data and "citation" in data


def test_verify_dataset_presence_nested_visa_layout(tmp_path):
    """Handles nested VisA_20220922/<category> folder structure cleanly."""
    nested = tmp_path / "VisA_20220922"
    for cat in DATASET_CATALOG["visa"]["categories"]:
        d = nested / cat / "Data" / "Images" / "Normal"
        d.mkdir(parents=True)
        Image.new("RGB", (16, 16), (100, 100, 100)).save(d / "000.png")
    res = verify_dataset_presence("visa", mount_path=str(tmp_path))
    assert res["is_complete"] is True
    assert res["is_real"] is True
    assert len(res["verified_categories"]) == len(DATASET_CATALOG["visa"]["categories"])


def test_vista_transform_preserves_uint8_01_pil_masks():
    """Regression test: real VisA anomaly masks use uint8 instance IDs {0, 1, 2, 3, ...}."""
    from vista_vlm.data.transforms import VISTATransform

    img = Image.new("RGB", (100, 100), (128, 128, 128))
    tf = VISTATransform(image_size=112, is_training=False)

    for label_val in (1, 2, 3, 15):
        m_arr = np.zeros((100, 100), dtype=np.uint8)
        m_arr[40:60, 40:60] = label_val  # VisA-style instance-ID encoding
        mask_pil = Image.fromarray(m_arr)
        _, m_t = tf(img, mask_pil)
        assert m_t.shape == (1, 112, 112)
        assert float(m_t.max().item()) == 1.0, f"Mask value {label_val} was dropped!"
        assert float(m_t.sum().item()) > 100.0

