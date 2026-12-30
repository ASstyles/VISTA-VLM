"""
VISTA-VLM VisA Dataset Loader (V7.0 Research-Grade Upgrade).
============================================================
Supports:
  1. Official VisA split protocol parsing from CSV metadata (image_list.csv, split_csv/*.csv)
  2. Strict four-partition scientific experiment protocol:
     - 'train': Nominal normal reference images (model training & nominal memory bank)
     - 'val_calibration': Independent held-out normal images (split-conformal calibration)
     - 'val_tuning': Independent held-out labelled normal + defective images (selective prediction tuning)
     - 'test': Final, untouched blind evaluation partition (normal + defective)
  3. Image-mask correspondence validation and dimension matching
  4. Cross-partition duplicate identity and leakage detection
  5. Deterministic fallback protocol with explicit metadata classification when CSV is absent
"""

from __future__ import annotations

import os
import csv
import glob
from PIL import Image
from typing import List, Optional, Dict, Any, Tuple
from vista_vlm.data.common_schema import ImageSample
from vista_vlm.data.base import BaseAnomalyDataset
from vista_vlm.data.splits import (
    deterministic_stratified_split,
    get_category_exposure_classification,
    validate_no_partition_leakage,
)
from vista_vlm.utils.registry import DATASET_REGISTRY
from vista_vlm.utils.logger import setup_logger

logger = setup_logger("vista_vlm.data.visa")

VISA_CATEGORIES = [
    "candle", "capsules", "cashew", "chewinggum", "fryum",
    "macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum"
]


@DATASET_REGISTRY.register("visa")
class VisADataset(BaseAnomalyDataset):
    """
    VisA (Visual Anomaly) Dataset Loader.
    Standardized to four disjoint partitions with strict split provenance.
    """
    def __init__(
        self,
        root_dir: str,
        category: str = "candle",
        split: str = "train",
        val_ratio: float = 0.20,
        tuning_ratio: float = 0.20,
        selection_ratio: float = 0.15,
        risk_audit_ratio: float = 0.0,
        seed: int = 42,
        image_size: int = 518,
        split_csv_path: Optional[str] = None,
        protocol: str = "4partition",
    ):
        self.category = category
        self.split = split
        self.val_ratio = val_ratio
        self.tuning_ratio = tuning_ratio
        self.selection_ratio = selection_ratio
        self.risk_audit_ratio = risk_audit_ratio
        self.seed = seed
        self.split_csv_path = split_csv_path
        self.protocol = protocol
        self.exposure_info = get_category_exposure_classification("visa", category)

        samples, proto_name, split_meta = self._load_samples(
            root_dir=root_dir,
            category=category,
            val_ratio=val_ratio,
            tuning_ratio=tuning_ratio,
            selection_ratio=selection_ratio,
            risk_audit_ratio=risk_audit_ratio,
            seed=seed,
            split_csv_path=split_csv_path,
            protocol=protocol,
        )
        self.split_protocol = proto_name
        self.split_metadata = split_meta

        # Enforce zero cross-partition overlap at load time
        parts: Dict[str, List[ImageSample]] = {}
        for s in samples:
            parts.setdefault(s.split, []).append(s)
        validate_no_partition_leakage(parts, check_content_hash=False)

        filtered = [s for s in samples if s.split == split]
        super().__init__(filtered, image_size=image_size, is_training=(split == "train"))

    @classmethod
    def _find_official_split_csv(cls, root_dir: str, category: str, custom_path: Optional[str] = None) -> Optional[str]:
        """Locates official VisA split CSV metadata."""
        if custom_path and os.path.exists(custom_path):
            return custom_path

        candidates = [
            os.path.join(root_dir, "split_csv", f"{category}.csv"),
            os.path.join(root_dir, "split_csv", "1cls.csv"),
            os.path.join(root_dir, "image_list.csv"),
            os.path.join(root_dir, f"{category}_split.csv"),
            os.path.join(root_dir, f"{category}.csv"),
            os.path.join(root_dir, "splits", f"{category}.csv"),
        ]
        for cand in candidates:
            if os.path.exists(cand) and os.path.isfile(cand):
                return cand
        return None

    @classmethod
    def _load_samples(
        cls,
        root_dir: str,
        category: str,
        val_ratio: float = 0.20,
        tuning_ratio: float = 0.20,
        selection_ratio: float = 0.15,
        risk_audit_ratio: float = 0.0,
        seed: int = 42,
        split_csv_path: Optional[str] = None,
        protocol: str = "4partition",
    ) -> Tuple[List[ImageSample], str, Dict[str, Any]]:
        cat_dir = os.path.join(root_dir, category)
        if not os.path.exists(cat_dir) and not os.path.exists(root_dir):
            raise FileNotFoundError(f"VisA directory not found: {cat_dir} or {root_dir}")

        official_csv = cls._find_official_split_csv(root_dir, category, split_csv_path)

        if official_csv is not None:
            return cls._load_from_official_csv(
                csv_path=official_csv,
                root_dir=root_dir,
                category=category,
                val_ratio=val_ratio,
                tuning_ratio=tuning_ratio,
                selection_ratio=selection_ratio,
                risk_audit_ratio=risk_audit_ratio,
                seed=seed,
                protocol=protocol,
            )
        else:
            return cls._load_from_folder_structure(
                root_dir=root_dir,
                category=category,
                val_ratio=val_ratio,
                tuning_ratio=tuning_ratio,
                seed=seed
            )

    @classmethod
    def _load_from_official_csv(
        cls,
        csv_path: str,
        root_dir: str,
        category: str,
        val_ratio: float = 0.20,
        tuning_ratio: float = 0.20,
        selection_ratio: float = 0.15,
        risk_audit_ratio: float = 0.0,
        seed: int = 42,
        protocol: str = "4partition",
    ) -> Tuple[List[ImageSample], str, Dict[str, Any]]:
        """Parses official VisA split CSV and validates integrity."""
        logger.info(f"Parsing official VisA split CSV: {csv_path} for category '{category}'")
        samples: List[ImageSample] = []
        raw_train_normal: List[Tuple[str, Optional[str]]] = []
        raw_test_normal: List[Tuple[str, Optional[str]]] = []
        raw_test_anomaly: List[Tuple[str, Optional[str]]] = []

        seen_images = set()

        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)

            # Detect column names flexibly
            img_col = next((c for c in reader.fieldnames or [] if c.lower() in ("image", "image_path", "filename")), None)
            mask_col = next((c for c in reader.fieldnames or [] if c.lower() in ("mask", "mask_path")), None)
            split_col = next((c for c in reader.fieldnames or [] if c.lower() in ("split", "set")), None)
            label_col = next((c for c in reader.fieldnames or [] if c.lower() in ("label", "anomaly", "cls")), None)
            cat_col = next((c for c in reader.fieldnames or [] if c.lower() in ("category", "object")), None)

            if not img_col or not split_col:
                raise ValueError(f"Malformed VisA CSV {csv_path}: Missing required 'image' and 'split' columns.")

            for row in reader:
                if cat_col and row[cat_col].strip().lower() != category.lower():
                    continue

                rel_img = (row.get(img_col) or "").strip().replace("\\", "/")
                if not rel_img:
                    raise ValueError(f"Malformed VisA CSV {csv_path}: Empty image path in row {row}")

                abs_img = os.path.join(root_dir, rel_img) if not os.path.isabs(rel_img) else rel_img
                if not os.path.exists(abs_img):
                    # Try resolving relative to category dir
                    cand = os.path.join(root_dir, category, rel_img)
                    if os.path.exists(cand):
                        abs_img = cand
                    else:
                        raise ValueError(f"Malformed VisA CSV {csv_path}: Referenced image not found: {abs_img}")

                if abs_img in seen_images:
                    raise ValueError(f"Duplicate image identity across splits detected in VisA CSV: {abs_img}")
                seen_images.add(abs_img)

                abs_mask = None
                if mask_col and (row.get(mask_col) or "").strip():
                    rel_mask = row[mask_col].strip().replace("\\", "/")
                    cand_mask = os.path.join(root_dir, rel_mask) if not os.path.isabs(rel_mask) else rel_mask
                    if not os.path.exists(cand_mask):
                        raise ValueError(f"Malformed VisA CSV {csv_path}: Referenced mask not found: {cand_mask}")
                    abs_mask = cand_mask

                s_split = (row.get(split_col) or "").strip().lower()
                if s_split not in ("train", "training", "test", "testing", "val", "validation"):
                    raise ValueError(f"Malformed VisA CSV {csv_path}: Invalid split value '{s_split}'")

                is_anom = False
                if label_col:
                    l_val = (row.get(label_col) or "").strip().lower()
                    if l_val in ("anomaly", "anomalous", "1", "defect", "defective"):
                        is_anom = True
                    elif l_val in ("normal", "good", "0"):
                        is_anom = False
                    else:
                        raise ValueError(f"Malformed VisA CSV {csv_path}: Invalid label value '{l_val}'")

                if s_split in ("train", "training"):
                    if is_anom:
                        raise ValueError(
                            f"Malformed VisA CSV {csv_path}: Anomalous sample assigned to train split: {abs_img}"
                        )
                    raw_train_normal.append((abs_img, abs_mask))
                else:
                    if is_anom:
                        raw_test_anomaly.append((abs_img, abs_mask))
                    else:
                        raw_test_normal.append((abs_img, abs_mask))

        # Deterministic seeded stratified partition assignment (no filename-order bias!)
        is_v8_split = protocol in ("5partition", "6partition")
        proto_tag = (
            f"official_visa_split_csv_v8_{protocol}" if is_v8_split else "official_visa_split_csv"
        )

        # Normal train -> train vs val_calibration (vs val_select normal in v8)
        tr_ratios: Dict[str, float] = {
            "val_calibration": max(0.05, val_ratio),
            "train": max(0.20, 1.0 - val_ratio),
        }
        tr_parts = deterministic_stratified_split(raw_train_normal, tr_ratios, seed=seed, key_fn=lambda x: x[0])
        for sp, items in tr_parts.items():
            for p, m in items:
                with Image.open(p) as img:
                    w, h = img.size
                img_id = os.path.splitext(os.path.basename(p))[0]
                samples.append(ImageSample(
                    image_path=p,
                    mask_path=m,
                    category=category,
                    split=sp,
                    is_anomaly=False,
                    defect_type="normal",
                    width=w,
                    height=h,
                    image_id=f"visa_{category}_{sp}_{img_id}",
                    split_protocol=proto_tag,
                ))

        # Test normal & anomaly -> seeded stratified split into val_select / val_tuning / val_risk_audit / test
        def _build_eval_ratios() -> Dict[str, float]:
            if protocol == "5partition":
                r_sel = max(0.0, selection_ratio)
                r_tune = max(0.0, tuning_ratio)
                r_test = max(0.20, 1.0 - r_sel - r_tune)
                return {"val_select": r_sel, "val_tuning": r_tune, "test": r_test}
            if protocol == "6partition":
                r_sel = max(0.0, selection_ratio)
                r_tune = max(0.0, tuning_ratio)
                r_audit = max(0.0, risk_audit_ratio)
                r_test = max(0.20, 1.0 - r_sel - r_tune - r_audit)
                out = {"val_select": r_sel, "val_tuning": r_tune, "test": r_test}
                if r_audit > 0.0:
                    out["val_risk_audit"] = r_audit
                return out
            r_tune = max(0.0, tuning_ratio)
            return {"val_tuning": r_tune, "test": max(0.20, 1.0 - r_tune)}

        eval_ratios = _build_eval_ratios()
        # Keep non-zero partitions only
        eval_ratios = {k: v for k, v in eval_ratios.items() if v > 0.0}

        norm_eval_parts = deterministic_stratified_split(raw_test_normal, eval_ratios, seed=seed + 101, key_fn=lambda x: x[0])
        for sp, items in norm_eval_parts.items():
            for p, m in items:
                with Image.open(p) as img:
                    w, h = img.size
                img_id = os.path.splitext(os.path.basename(p))[0]
                samples.append(ImageSample(
                    image_path=p,
                    mask_path=m,
                    category=category,
                    split=sp,
                    is_anomaly=False,
                    defect_type="normal",
                    width=w,
                    height=h,
                    image_id=f"visa_{category}_{sp}_normal_{img_id}",
                    split_protocol=proto_tag,
                ))

        anom_eval_parts = deterministic_stratified_split(raw_test_anomaly, eval_ratios, seed=seed + 202, key_fn=lambda x: x[0])
        for sp, items in anom_eval_parts.items():
            for p, m in items:
                with Image.open(p) as img:
                    w, h = img.size
                img_id = os.path.splitext(os.path.basename(p))[0]
                samples.append(ImageSample(
                    image_path=p,
                    mask_path=m,
                    category=category,
                    split=sp,
                    is_anomaly=True,
                    defect_type="anomaly",
                    width=w,
                    height=h,
                    image_id=f"visa_{category}_{sp}_anomaly_{img_id}",
                    split_protocol=proto_tag,
                ))

        meta = {
            "protocol": proto_tag,
            "csv_path": csv_path,
            "seed": seed,
            "total_samples": len(samples),
            "split_counts": {
                sp: sum(1 for s in samples if s.split == sp)
                for sp in ("train", "val_select", "val_calibration", "val_tuning", "val_risk_audit", "test")
            },
            "exposure": get_category_exposure_classification("visa", category),
        }
        return samples, proto_tag, meta

    @classmethod
    def _load_from_folder_structure(
        cls,
        root_dir: str,
        category: str,
        val_ratio: float = 0.20,
        tuning_ratio: float = 0.20,
        seed: int = 42
    ) -> Tuple[List[ImageSample], str, Dict[str, Any]]:
        """
        Deterministic folder-based four-partition protocol when official split CSV is unavailable.
        Uses deterministic strided partitioning without non-deterministic shuffling.
        """
        cat_dir = os.path.join(root_dir, category)
        normal_dirs = [
            os.path.join(cat_dir, "Data", "Images", "Normal"),
            os.path.join(cat_dir, "train", "normal"),
            os.path.join(cat_dir, "normal"),
            os.path.join(root_dir, "Data", "Images", "Normal")
        ]
        anomaly_dirs = [
            os.path.join(cat_dir, "Data", "Images", "Anomaly"),
            os.path.join(cat_dir, "test", "anomaly"),
            os.path.join(cat_dir, "anomaly"),
            os.path.join(root_dir, "Data", "Images", "Anomaly")
        ]
        mask_dirs = [
            os.path.join(cat_dir, "Data", "Masks", "Anomaly"),
            os.path.join(cat_dir, "ground_truth"),
            os.path.join(cat_dir, "mask"),
            os.path.join(root_dir, "Data", "Masks", "Anomaly")
        ]

        found_normal = [d for d in normal_dirs if os.path.exists(d)]
        found_anomaly = [d for d in anomaly_dirs if os.path.exists(d)]
        found_mask = [d for d in mask_dirs if os.path.exists(d)]

        if not found_normal:
            raise FileNotFoundError(f"No normal images directory found for VisA category {category}")

        samples: List[ImageSample] = []
        normal_files = sorted(glob.glob(os.path.join(found_normal[0], "*.*")))
        valid_exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
        normal_files = [f for f in normal_files if f.lower().endswith(valid_exts)]

        # Deterministic 4-way partition of normal files:
        # Allocates at least 20 for val_calibration when n >= 38 to guarantee finite-sample alpha=0.05
        n_total_norm = len(normal_files)
        if n_total_norm >= 38:
            n_cal = 20
            n_test_norm = max(1, int(n_total_norm * 0.15))
            n_train = n_total_norm - n_cal - n_test_norm
            train_norm_files = set(normal_files[:n_train])
            cal_norm_files = set(normal_files[n_train:n_train + n_cal])
        elif n_total_norm >= 5:
            n_cal = max(1, int(n_total_norm * val_ratio))
            n_test_norm = max(1, int(n_total_norm * 0.20))
            n_train = n_total_norm - n_cal - n_test_norm

            train_norm_files = set(normal_files[:n_train])
            cal_norm_files = set(normal_files[n_train:n_train + n_cal])
        elif n_total_norm >= 3:
            train_norm_files = {normal_files[0]}
            cal_norm_files = {normal_files[1]}
        else:
            train_norm_files = set(normal_files[:1])
            cal_norm_files = set(normal_files[1:]) if len(normal_files) > 1 else set(normal_files)

        for p in normal_files:
            with Image.open(p) as img:
                w, h = img.size
            img_id = os.path.splitext(os.path.basename(p))[0]
            if p in train_norm_files:
                split_tag = "train"
            elif p in cal_norm_files:
                split_tag = "val_calibration"
            else:
                split_tag = "test"

            samples.append(ImageSample(
                image_path=p,
                mask_path=None,
                category=category,
                split=split_tag,
                is_anomaly=False,
                defect_type="normal",
                width=w,
                height=h,
                image_id=f"visa_{category}_{split_tag}_{img_id}",
                split_protocol="deterministic_folder_partition"
            ))

        # Anomalous test images -> partition into val_tuning (25%) and test (75%)
        if found_anomaly:
            anomaly_files = sorted(glob.glob(os.path.join(found_anomaly[0], "*.*")))
            anomaly_files = [f for f in anomaly_files if f.lower().endswith(valid_exts)]
            mask_dir = found_mask[0] if found_mask else None

            n_anom = len(anomaly_files)
            n_tune_anom = max(1, int(n_anom * tuning_ratio)) if n_anom >= 4 else (1 if n_anom >= 2 else 0)
            tune_anom_set = set(anomaly_files[:n_tune_anom])

            for p in anomaly_files:
                with Image.open(p) as img:
                    w, h = img.size
                img_id = os.path.splitext(os.path.basename(p))[0]
                mask_path = None
                if mask_dir:
                    expected = os.path.join(mask_dir, f"{img_id}.png")
                    if os.path.exists(expected):
                        mask_path = expected
                    else:
                        # Try without padding or alternative naming
                        alt_cand = os.path.join(mask_dir, os.path.basename(p))
                        if os.path.exists(alt_cand):
                            mask_path = alt_cand

                split_tag = "val_tuning" if p in tune_anom_set else "test"
                samples.append(ImageSample(
                    image_path=p,
                    mask_path=mask_path,
                    category=category,
                    split=split_tag,
                    is_anomaly=True,
                    defect_type="anomaly",
                    width=w,
                    height=h,
                    image_id=f"visa_{category}_{split_tag}_anomaly_{img_id}",
                    split_protocol="deterministic_folder_partition"
                ))

        meta = {
            "protocol": "deterministic_folder_partition",
            "csv_path": None,
            "total_samples": len(samples),
            "split_counts": {
                "train": sum(1 for s in samples if s.split == "train"),
                "val_calibration": sum(1 for s in samples if s.split == "val_calibration"),
                "val_tuning": sum(1 for s in samples if s.split == "val_tuning"),
                "test": sum(1 for s in samples if s.split == "test")
            }
        }
        return samples, "deterministic_folder_partition", meta
