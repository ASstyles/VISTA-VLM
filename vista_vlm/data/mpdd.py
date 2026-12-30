import os
import glob
from PIL import Image
from typing import Dict, List
from vista_vlm.data.common_schema import ImageSample
from vista_vlm.data.base import BaseAnomalyDataset
from vista_vlm.data.splits import deterministic_stratified_split, validate_no_partition_leakage
from vista_vlm.utils.registry import DATASET_REGISTRY

MPDD_CATEGORIES = [
    "bracket_black", "bracket_brown", "bracket_white",
    "connector", "metal_plate", "tubes"
]
VALID_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


@DATASET_REGISTRY.register("mpdd")
class MPDDDataset(BaseAnomalyDataset):
    """
    MPDD (Metal Parts Defect Dataset) Loader (V8.0).
    Uses deterministic seeded stratified splitting (`4partition`, `5partition`, `6partition`)
    and enforces zero cross-partition overlap at load time.
    """
    def __init__(
        self,
        root_dir: str,
        category: str = "bracket_black",
        split: str = "train",
        val_ratio: float = 0.2,
        tuning_ratio: float = 0.2,
        selection_ratio: float = 0.0,
        risk_audit_ratio: float = 0.0,
        seed: int = 42,
        image_size: int = 518,
    ):
        samples = self._load_samples(
            root_dir, category, val_ratio, tuning_ratio, seed,
            selection_ratio=selection_ratio, risk_audit_ratio=risk_audit_ratio,
        )
        parts: Dict[str, List[ImageSample]] = {}
        for s in samples:
            parts.setdefault(s.split, []).append(s)
        validate_no_partition_leakage(parts, check_content_hash=False)
        filtered = [s for s in samples if s.split == split]
        self.split_protocol = "deterministic_seeded_stratified"
        super().__init__(filtered, image_size=image_size, is_training=(split == "train"))
        self.category = category
        self.split = split

    @staticmethod
    def _load_samples(
        root_dir: str,
        category: str,
        val_ratio: float = 0.2,
        tuning_ratio: float = 0.2,
        seed: int = 42,
        selection_ratio: float = 0.0,
        risk_audit_ratio: float = 0.0,
    ) -> List[ImageSample]:
        cat_dir = os.path.join(root_dir, category)
        if not os.path.exists(cat_dir):
            raise FileNotFoundError(f"MPDD category directory not found: {cat_dir}")

        samples: List[ImageSample] = []

        # Train normal -> train vs val_calibration
        train_good_dir = os.path.join(cat_dir, "train", "good")
        if os.path.exists(train_good_dir):
            train_files = sorted(f for f in glob.glob(os.path.join(train_good_dir, "*.*")) if f.lower().endswith(VALID_EXTS))
            tr_parts = deterministic_stratified_split(
                train_files,
                {"val_calibration": max(0.05, val_ratio), "train": max(0.2, 1.0 - val_ratio)},
                seed=seed,
            )
            for sp, files in tr_parts.items():
                for p in files:
                    with Image.open(p) as img:
                        w, h = img.size
                    img_id = os.path.splitext(os.path.basename(p))[0]
                    samples.append(ImageSample(
                        image_path=p,
                        mask_path=None,
                        category=category,
                        split=sp,
                        is_anomaly=False,
                        defect_type="good",
                        width=w,
                        height=h,
                        image_id=f"mpdd_{category}_{sp}_{img_id}",
                        split_protocol="deterministic_seeded_stratified",
                    ))

        eval_ratios = {
            k: v for k, v in {
                "val_select": max(0.0, selection_ratio),
                "val_tuning": max(0.0, tuning_ratio),
                "val_risk_audit": max(0.0, risk_audit_ratio),
                "test": max(0.2, 1.0 - selection_ratio - tuning_ratio - risk_audit_ratio),
            }.items() if v > 0.0
        }

        # Test -> stratified split per defect class
        test_dir = os.path.join(cat_dir, "test")
        gt_dir = os.path.join(cat_dir, "ground_truth")
        if os.path.exists(test_dir):
            for dtype_idx, dtype in enumerate(sorted(os.listdir(test_dir))):
                dtype_path = os.path.join(test_dir, dtype)
                if not os.path.isdir(dtype_path):
                    continue
                files = sorted(f for f in glob.glob(os.path.join(dtype_path, "*.*")) if f.lower().endswith(VALID_EXTS))
                dt_parts = deterministic_stratified_split(files, eval_ratios, seed=seed + 100 + dtype_idx)
                for sp, part_files in dt_parts.items():
                    for p in part_files:
                        with Image.open(p) as img:
                            w, h = img.size
                        img_id = os.path.splitext(os.path.basename(p))[0]
                        is_anomaly = (dtype != "good")
                        mask_path = None
                        if is_anomaly:
                            expected = os.path.join(gt_dir, dtype, f"{img_id}_mask.png")
                            if not os.path.exists(expected):
                                expected = os.path.join(gt_dir, dtype, f"{img_id}.png")
                            if os.path.exists(expected):
                                mask_path = expected

                        samples.append(ImageSample(
                            image_path=p,
                            mask_path=mask_path,
                            category=category,
                            split=sp,
                            is_anomaly=is_anomaly,
                            defect_type=dtype,
                            width=w,
                            height=h,
                            image_id=f"mpdd_{category}_{sp}_{dtype}_{img_id}",
                            split_protocol="deterministic_seeded_stratified",
                        ))

        return samples
