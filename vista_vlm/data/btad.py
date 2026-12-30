import os
import glob
from PIL import Image
from typing import Dict, List
from vista_vlm.data.common_schema import ImageSample
from vista_vlm.data.base import BaseAnomalyDataset
from vista_vlm.data.splits import deterministic_stratified_split, validate_no_partition_leakage
from vista_vlm.utils.registry import DATASET_REGISTRY

BTAD_CATEGORIES = ["01", "02", "03"]
VALID_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


@DATASET_REGISTRY.register("btad")
class BTADDataset(BaseAnomalyDataset):
    """
    BeanTech Anomaly Detection (BTAD) Dataset Loader (V8.0).
    Uses deterministic seeded stratified splitting (`4partition`, `5partition`, `6partition`)
    and enforces zero cross-partition overlap at load time.
    """
    def __init__(
        self,
        root_dir: str,
        category: str = "01",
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
            raise FileNotFoundError(f"BTAD category directory not found: {cat_dir}")

        samples: List[ImageSample] = []

        # Train ok -> train vs val_calibration
        train_ok_dir = os.path.join(cat_dir, "train", "ok")
        if os.path.exists(train_ok_dir):
            train_files = sorted(f for f in glob.glob(os.path.join(train_ok_dir, "*.*")) if f.lower().endswith(VALID_EXTS))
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
                        defect_type="ok",
                        width=w,
                        height=h,
                        image_id=f"btad_{category}_{sp}_{img_id}",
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

        # Test ok -> stratified split
        test_ok_dir = os.path.join(cat_dir, "test", "ok")
        if os.path.exists(test_ok_dir):
            ok_files = sorted(f for f in glob.glob(os.path.join(test_ok_dir, "*.*")) if f.lower().endswith(VALID_EXTS))
            ok_parts = deterministic_stratified_split(ok_files, eval_ratios, seed=seed + 101)
            for sp, files in ok_parts.items():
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
                        defect_type="ok",
                        width=w,
                        height=h,
                        image_id=f"btad_{category}_{sp}_ok_{img_id}",
                        split_protocol="deterministic_seeded_stratified",
                    ))

        # Test ko -> stratified split
        test_ko_dir = os.path.join(cat_dir, "test", "ko")
        gt_dir = os.path.join(cat_dir, "ground_truth", "ko")
        if os.path.exists(test_ko_dir):
            ko_files = sorted(f for f in glob.glob(os.path.join(test_ko_dir, "*.*")) if f.lower().endswith(VALID_EXTS))
            ko_parts = deterministic_stratified_split(ko_files, eval_ratios, seed=seed + 202)
            for sp, files in ko_parts.items():
                for p in files:
                    with Image.open(p) as img:
                        w, h = img.size
                    img_id = os.path.splitext(os.path.basename(p))[0]
                    mask_path = os.path.join(gt_dir, f"{img_id}.png")
                    if not os.path.exists(mask_path):
                        mask_path = os.path.join(gt_dir, f"{img_id}.bmp")
                    samples.append(ImageSample(
                        image_path=p,
                        mask_path=mask_path if os.path.exists(mask_path) else None,
                        category=category,
                        split=sp,
                        is_anomaly=True,
                        defect_type="ko",
                        width=w,
                        height=h,
                        image_id=f"btad_{category}_{sp}_ko_{img_id}",
                        split_protocol="deterministic_seeded_stratified",
                    ))

        return samples
