#!/usr/bin/env python3
"""
VISTA-VLM V7.3 Dataset Acquisition & Scientific Provenance Verifier.
====================================================================
Automates acquisition, resumable download, disk-space safeguards, checksum
verification, deep integrity auditing (broken images/masks, duplicates,
image-mask correspondence), and reproducible acquisition manifests for:
  1. MVTec AD (CC BY-NC-SA 4.0) — registration required at mvtec.com
  2. VisA (Amazon Spot-Diff Research License) — public official AWS S3 tarball
  3. BTAD (BeanTech Anomaly Detection Dataset) — official host unreachable; see mirror docs
  4. MPDD (Metal Parts Defect Dataset, CC BY-NC 4.0) — manual link via official GitHub

Strictly isolates `data/real/` from `data/synthetic_fixtures/` and `data/manifests/`.
Never fabricates downloads or mixes synthetic fixtures into real-data metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tarfile
import time
import urllib.request
import zipfile
from typing import Any, Dict, List, Optional

from PIL import Image

from vista_vlm.utils.logger import setup_logger

logger = setup_logger("vista_vlm.acquire_datasets")

VALID_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")

DATASET_CATALOG: Dict[str, Dict[str, Any]] = {
    "mvtec": {
        "name": "MVTec Anomaly Detection (MVTec AD)",
        "url": None,  # Legacy mydrive.ch share returns HTTP 404; registration required on official site
        "legacy_url_status": "HTTP 404 (deprecated mydrive.ch link removed in V7.3)",
        "archive_name": "mvtec_anomaly_detection.tar.xz",
        "expected_sha256": "4e3415c8f85f838634e0fe93c524e93144ef8795995cfbf0062bc6ec54db31f1",
        "estimated_archive_bytes": 5_260_000_000,
        "homepage": "https://www.mvtec.com/company/research/datasets/mvtec-ad",
        "manual_action_required": (
            "Complete the free non-commercial license registration form at "
            "https://www.mvtec.com/company/research/datasets/mvtec-ad, download "
            "mvtec_anomaly_detection.tar.xz, verify SHA-256, and extract into data/real/mvtec_ad/."
        ),
        "license": "Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)",
        "commercial_use_permitted": False,
        "citation": "Bergmann et al., MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection, CVPR 2019",
        "categories": [
            "bottle", "cable", "capsule", "carpet", "grid",
            "hazelnut", "leather", "metal_nut", "pill", "screw",
            "tile", "toothbrush", "transistor", "wood", "zipper",
        ],
        "default_mount_path": "data/real/mvtec_ad",
        "alias_mount_paths": ["data/real/mvtec"],
        "version": "1.0 (official release)",
    },
    "visa": {
        "name": "Visual Anomaly (VisA)",
        "url": "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar",
        "archive_name": "VisA_20220922.tar",
        "expected_sha256": "2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362",
        "legacy_recorded_sha256": "8d3ea51f08e1ecba9f49b6b77c578f7dbbdfceb43d54406216599b823e5950d8",
        "estimated_archive_bytes": 1_929_840_640,
        "homepage": "https://github.com/amazon-science/spot-diff",
        "manual_action_required": None,
        "license": "Creative Commons Attribution 4.0 International (CC BY 4.0) — verified in LICENSE-DATASET",
        "commercial_use_permitted": True,
        "citation": "Zou et al., Spot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation, ECCV 2022",
        "categories": [
            "candle", "capsules", "cashew", "chewinggum", "fryum",
            "macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum",
        ],
        "default_mount_path": "data/real/visa",
        "alias_mount_paths": [],
        "version": "2022-09-22",
    },
    "btad": {
        "name": "BeanTech Anomaly Detection (BTAD)",
        "url": None,  # Official host dm.infor.uva.es fails DNS resolution as of 2026-12-29
        "legacy_url_status": "DNS resolution failure (dm.infor.uva.es unreachable)",
        "archive_name": "btad.zip",
        "expected_sha256": "4b17540ea9039a7386ee35c8e3305530dfcf9cf399aa4ca6795f745e33dcf7d7",
        "estimated_archive_bytes": 1_000_000_000,
        "homepage": "https://github.com/dataset-ninja/btad",
        "manual_action_required": (
            "The legacy University of Valladolid host (dm.infor.uva.es) is unreachable. "
            "Obtain BTAD under its research license via https://github.com/dataset-ninja/btad "
            "or the authors' official release link, verify integrity, and unpack into data/real/btad/."
        ),
        "license": "Research Use Only",
        "commercial_use_permitted": False,
        "citation": "Mishra et al., VT-ADL: A Vision Transformer Network for Image Anomaly Detection and Localization, WACV 2021",
        "categories": ["01", "02", "03"],
        "default_mount_path": "data/real/btad",
        "alias_mount_paths": [],
        "version": "1.0",
    },
    "mpdd": {
        "name": "Metal Parts Defect Dataset (MPDD)",
        "url": None,  # GitHub repository page hosts instructions/links, not a direct archive download
        "legacy_url_status": "GitHub webpage (not a direct archive URL)",
        "archive_name": "mpdd.zip",
        "expected_sha256": "d4e287a2a095cf28e1c64eb37456d9536d7a42bbca404bc51a141ebf1c3aa74b",
        "estimated_archive_bytes": 1_500_000_000,
        "homepage": "https://github.com/stepanje/MPDD",
        "manual_action_required": (
            "Visit https://github.com/stepanje/MPDD to download the official MPDD archive "
            "under CC BY-NC 4.0 and extract into data/real/mpdd/."
        ),
        "license": "Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)",
        "commercial_use_permitted": False,
        "citation": "Jezek et al., Deep Learning for Visual Anomaly Detection in Industrial Defect Recognition, IEEE Access 2021",
        "categories": ["bracket_black", "bracket_brown", "bracket_white", "connector", "metal_plate", "tubes"],
        "default_mount_path": "data/real/mpdd",
        "alias_mount_paths": [],
        "version": "1.0",
    },
}


def compute_file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def check_disk_space(target_dir: str, required_bytes: int, safety_factor: float = 2.5) -> Dict[str, Any]:
    os.makedirs(target_dir, exist_ok=True)
    usage = shutil.disk_usage(target_dir)
    needed = int(required_bytes * safety_factor)
    return {
        "free_bytes": usage.free,
        "total_bytes": usage.total,
        "required_bytes_with_margin": needed,
        "sufficient": usage.free >= needed,
    }


def _safe_extract_tar(archive_path: str, dest_dir: str) -> None:
    abs_dest = os.path.realpath(dest_dir)
    with tarfile.open(archive_path, "r:*") as tar:
        members = tar.getmembers()
        for m in members:
            target = os.path.realpath(os.path.join(abs_dest, m.name))
            if os.path.commonpath([abs_dest, target]) != abs_dest:
                raise RuntimeError(f"Unsafe tar member path traversal blocked: {m.name}")
        tar.extractall(path=abs_dest, members=members)


def _safe_extract_zip(archive_path: str, dest_dir: str) -> None:
    abs_dest = os.path.realpath(dest_dir)
    with zipfile.ZipFile(archive_path, "r") as z:
        for info in z.infolist():
            target = os.path.realpath(os.path.join(abs_dest, info.filename))
            if os.path.commonpath([abs_dest, target]) != abs_dest:
                raise RuntimeError(f"Unsafe zip member path traversal blocked: {info.filename}")
        z.extractall(path=abs_dest)


def deep_integrity_scan(mount_path: str, dataset_key: str, max_files_hash: Optional[int] = None) -> Dict[str, Any]:
    """
    Scans extracted dataset directory for:
      - broken/unreadable images and masks
      - exact duplicate files via SHA-256
      - anomaly image-to-mask correspondence
    """
    broken_images: List[str] = []
    broken_masks: List[str] = []
    missing_masks: List[str] = []
    dup_hashes: Dict[str, List[str]] = {}
    image_count = 0
    mask_count = 0

    for root_d, _, files in os.walk(mount_path):
        low_root = root_d.lower()
        is_mask_dir = "ground_truth" in low_root or os.sep + "masks" in low_root or low_root.endswith("masks")
        for fname in sorted(files):
            if not fname.lower().endswith(VALID_EXTS):
                continue
            fpath = os.path.join(root_d, fname)
            try:
                with Image.open(fpath) as im:
                    im.verify()
            except Exception as exc:
                if is_mask_dir:
                    broken_masks.append(f"{fpath}: {exc}")
                else:
                    broken_images.append(f"{fpath}: {exc}")
                continue

            if is_mask_dir:
                mask_count += 1
            else:
                image_count += 1
                if max_files_hash is None or image_count <= max_files_hash:
                    fh = compute_file_sha256(fpath)
                    dup_hashes.setdefault(fh, []).append(os.path.relpath(fpath, mount_path))
                # Check anomaly mask correspondence for VisA layout
                if dataset_key == "visa" and ("images" + os.sep + "anomaly") in low_root:
                    stem = os.path.splitext(fname)[0]
                    mask_dir = root_d.replace(os.sep + "Images" + os.sep, os.sep + "Masks" + os.sep)
                    if not (os.path.isfile(os.path.join(mask_dir, f"{stem}.png")) or os.path.isfile(os.path.join(mask_dir, fname))):
                        missing_masks.append(os.path.relpath(fpath, mount_path))

    duplicates = {h: paths for h, paths in dup_hashes.items() if len(paths) > 1}
    return {
        "image_count": image_count,
        "mask_count": mask_count,
        "broken_images": broken_images,
        "broken_masks": broken_masks,
        "missing_anomaly_masks": missing_masks,
        "duplicate_file_groups": len(duplicates),
        "duplicate_samples": dict(list(duplicates.items())[:10]),
        "integrity_ok": not (broken_images or broken_masks or missing_masks),
    }


def _find_category_dir(mount_path: str, cat: str) -> Optional[str]:
    """Finds category dir directly under mount_path or one nested folder inside (e.g. VisA_20220922/candle)."""
    direct = os.path.join(mount_path, cat)
    if os.path.isdir(direct):
        return direct
    if os.path.isdir(mount_path):
        for entry in os.listdir(mount_path):
            nested = os.path.join(mount_path, entry, cat)
            if os.path.isdir(nested):
                return nested
    return None


def _to_portable_relpath(path: str) -> str:
    """Converts a local path inside the repository to a portable POSIX relative path."""
    try:
        rel = os.path.relpath(os.path.abspath(path), os.path.abspath(os.getcwd()))
        if not rel.startswith(".."):
            return rel.replace("\\", "/")
    except ValueError:
        pass
    return path.replace("\\", "/")


def verify_dataset_presence(dataset_key: str, mount_path: Optional[str] = None) -> Dict[str, Any]:
    info = DATASET_CATALOG.get(dataset_key)
    if not info:
        raise ValueError(f"Unknown dataset key: {dataset_key}")

    path = mount_path or info["default_mount_path"]
    if mount_path is None and not os.path.isdir(path):
        for alias in info.get("alias_mount_paths", []):
            if os.path.isdir(alias):
                path = alias
                break
    exists = os.path.exists(path) and os.path.isdir(path)

    verified_categories = []
    missing_categories = []
    total_images = 0
    total_masks = 0

    for cat in info["categories"]:
        cat_p = _find_category_dir(path, cat) if exists else None
        if cat_p is not None:
            cat_imgs = 0
            for root_d, _, files in os.walk(cat_p):
                is_mask_dir = "ground_truth" in root_d.lower() or "masks" in root_d.lower()
                n_files = len([f for f in files if f.lower().endswith(VALID_EXTS)])
                if is_mask_dir:
                    total_masks += n_files
                else:
                    cat_imgs += n_files
                    total_images += n_files
            if cat_imgs > 0:
                verified_categories.append(cat)
            else:
                missing_categories.append(cat)
        else:
            missing_categories.append(cat)

    is_complete = exists and len(missing_categories) == 0 and total_images > 0
    return {
        "dataset": dataset_key,
        "name": info["name"],
        "version": info.get("version", "unknown"),
        "source_url": info["url"],
        "homepage": info["homepage"],
        "mount_path": _to_portable_relpath(path),
        "is_real": is_complete,
        "provenance": "real_public_dataset" if is_complete else "unavailable",
        "is_mounted": exists,
        "is_complete": is_complete,
        "verified_categories": verified_categories,
        "missing_categories": missing_categories,
        "expected_category_count": len(info["categories"]),
        "total_images": total_images,
        "total_masks": total_masks,
        "license": info["license"],
        "commercial_use_permitted": info["commercial_use_permitted"],
        "citation": info["citation"],
        "manual_action_required": info.get("manual_action_required"),
        "status": "MOUNTED_AND_VERIFIED" if is_complete else "ABSENT_OR_INCOMPLETE",
    }


def write_acquisition_manifest(
    dataset_key: str,
    mount_path: str,
    archive_path: Optional[str] = None,
    archive_sha256: Optional[str] = None,
    deep_scan: Optional[Dict[str, Any]] = None,
    output_dir: str = "data/manifests/real",
) -> str:
    """Writes a reproducible acquisition manifest JSON with SHA-256 and returns its path."""
    info = DATASET_CATALOG[dataset_key]
    presence = verify_dataset_presence(dataset_key, mount_path=mount_path)
    archive_bytes = os.path.getsize(archive_path) if (archive_path and os.path.isfile(archive_path)) else None
    if archive_sha256 is None and archive_path and os.path.isfile(archive_path):
        archive_sha256 = compute_file_sha256(archive_path)

    manifest: Dict[str, Any] = {
        "dataset_name": dataset_key,
        "display_name": info["name"],
        "dataset_version": info["version"],
        "is_real": bool(presence["is_complete"]),
        "provenance": presence["provenance"],
        "source": info["url"] or info["homepage"],
        "homepage": info["homepage"],
        "license": info["license"],
        "commercial_use_permitted": info["commercial_use_permitted"],
        "citation": info["citation"],
        "acquisition_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "archive_name": info["archive_name"],
        "archive_size_bytes": archive_bytes,
        "archive_sha256": archive_sha256,
        "mount_path": presence["mount_path"],
        "verified_categories": presence["verified_categories"],
        "missing_categories": presence["missing_categories"],
        "sample_count": presence["total_images"],
        "mask_count": presence["total_masks"],
        "deep_integrity": deep_scan,
        "split_protocol": "official_visa_split_csv" if dataset_key == "visa" else "official_train_test",
    }
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{dataset_key}_acquisition_manifest.json")
    tmp_path = f"{out_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    os.replace(tmp_path, out_path)
    logger.info(f"Wrote acquisition manifest: {out_path} (sha256={compute_file_sha256(out_path)[:12]}...)")
    return out_path


def audit_all_datasets() -> Dict[str, Any]:
    status = {}
    any_real = False
    all_ready = True
    for key in DATASET_CATALOG:
        report = verify_dataset_presence(key)
        status[key] = report
        if report["is_complete"]:
            any_real = True
        else:
            all_ready = False

    if all_ready:
        gate_b = "PASSED"
        reason = "All four physical industrial datasets mounted and verified."
    elif any_real:
        present = [k for k, v in status.items() if v["is_complete"]]
        missing = [k for k, v in status.items() if not v["is_complete"]]
        gate_b = "PARTIAL"
        reason = f"Mounted verified real datasets: {present}. Still absent/manual-action: {missing}."
    else:
        gate_b = "BLOCKED"
        reason = "Physical datasets not mounted in data/real/. Synthetic fixtures are used for development/CI verification only."

    return {
        "gate_b_status": gate_b,
        "any_real_dataset_mounted": any_real,
        "reason": reason,
        "datasets": status,
    }


def download_dataset(dataset_key: str, download_dir: str = "data/raw", extract: bool = True) -> None:
    info = DATASET_CATALOG.get(dataset_key)
    if not info:
        raise ValueError(f"Unknown dataset: {dataset_key}")

    url = info.get("url")
    if not url:
        logger.warning(
            f"Automated download unavailable for {info['name']}: {info.get('legacy_url_status', 'no direct URL')}.\n"
            f"Required action: {info.get('manual_action_required')}"
        )
        return

    os.makedirs(download_dir, exist_ok=True)
    space = check_disk_space(download_dir, int(info.get("estimated_archive_bytes", 2_000_000_000)))
    if not space["sufficient"]:
        raise RuntimeError(
            f"Insufficient disk space for {info['name']}: free={space['free_bytes']}, "
            f"required_with_margin={space['required_bytes_with_margin']}"
        )

    archive_path = os.path.join(download_dir, info["archive_name"])
    mount_path = info["default_mount_path"]

    existing_size = os.path.getsize(archive_path) if os.path.isfile(archive_path) else 0
    headers = {"User-Agent": "VISTA-VLM/7.3"}
    mode = "wb"
    if existing_size > 0:
        headers["Range"] = f"bytes={existing_size}-"
        mode = "ab"

    logger.info(f"Downloading {info['name']} from {url} (existing={existing_size} bytes)...")
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        if resp.status == 200 and existing_size > 0:
            # Server ignored Range header; restart cleanly
            mode = "wb"
            existing_size = 0
        total = int(resp.headers.get("Content-Length", 0)) + existing_size
        done = existing_size
        with open(archive_path, mode) as f:
            while chunk := resp.read(1024 * 1024):
                f.write(chunk)
                done += len(chunk)
    logger.info(f"Download complete: {archive_path} ({done} bytes; expected={total})")

    file_hash = compute_file_sha256(archive_path)
    expected = info.get("expected_sha256")
    if expected and file_hash != expected:
        raise RuntimeError(f"SHA-256 mismatch for {archive_path}: got {file_hash}, expected {expected}")
    logger.info(f"Archive SHA-256: {file_hash}")

    deep_scan = None
    if extract:
        os.makedirs(mount_path, exist_ok=True)
        if archive_path.endswith((".tar.xz", ".tar.gz", ".tar")):
            _safe_extract_tar(archive_path, mount_path)
        elif archive_path.endswith(".zip"):
            _safe_extract_zip(archive_path, mount_path)
        deep_scan = deep_integrity_scan(mount_path, dataset_key)
    write_acquisition_manifest(dataset_key, mount_path, archive_path, file_hash, deep_scan)


def main():
    parser = argparse.ArgumentParser(description="VISTA-VLM V7.3 Dataset Acquisition & Provenance Verifier")
    parser.add_argument("--audit", action="store_true", help="Audit presence and integrity of physical datasets")
    parser.add_argument("--deep-scan", choices=list(DATASET_CATALOG.keys()), help="Run deep corruption/duplicate scan and emit manifest")
    parser.add_argument("--download", choices=list(DATASET_CATALOG.keys()) + ["all"], help="Download specified dataset")
    parser.add_argument("--info", choices=list(DATASET_CATALOG.keys()) + ["all"], help="Display dataset licensing and citation info")
    args = parser.parse_args()

    if args.deep_scan:
        info = DATASET_CATALOG[args.deep_scan]
        mp = info["default_mount_path"]
        arch = os.path.join("data/raw", info["archive_name"])
        scan = deep_integrity_scan(mp, args.deep_scan)
        mpath = write_acquisition_manifest(args.deep_scan, mp, arch if os.path.isfile(arch) else None, deep_scan=scan)
        print(json.dumps({"manifest_path": mpath, "deep_scan": scan}, indent=2))
        return

    if args.audit or (not args.download and not args.info):
        summary = audit_all_datasets()
        print("\n" + "=" * 72)
        print("VISTA-VLM V7.3 DATASET PROVENANCE & GATE B AUDIT")
        print("=" * 72)
        print(f"Gate B Status: {summary['gate_b_status']}")
        print(f"Details: {summary['reason']}\n")
        for _, v in summary["datasets"].items():
            print(f"  [{v['status']}] {v['name']}: {v['mount_path']}")
            print(f"     Categories verified: {len(v['verified_categories'])}/{v['expected_category_count']} | Images: {v['total_images']} | Masks: {v['total_masks']}")
            print(f"     License: {v['license']} | Commercial use permitted: {v['commercial_use_permitted']}")
            if not v["is_complete"] and v.get("manual_action_required"):
                print(f"     Action: {v['manual_action_required']}")
        print("=" * 72)
        return

    if args.info:
        targets = list(DATASET_CATALOG.keys()) if args.info == "all" else [args.info]
        for t in targets:
            info = DATASET_CATALOG[t]
            print(f"\nDataset: {info['name']}")
            print(f"Homepage: {info['homepage']}")
            print(f"License: {info['license']}")
            print(f"Citation: {info['citation']}")
            if info.get("manual_action_required"):
                print(f"Manual action: {info['manual_action_required']}")

    if args.download:
        targets = list(DATASET_CATALOG.keys()) if args.download == "all" else [args.download]
        for t in targets:
            download_dataset(t)


if __name__ == "__main__":
    main()
