import os
import glob
import random
from PIL import Image
from typing import List
from vista_vlm.data.common_schema import ImageSample
from vista_vlm.data.base import BaseAnomalyDataset
from vista_vlm.utils.registry import DATASET_REGISTRY

BTAD_CATEGORIES = ["01", "02", "03"]
VALID_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


@DATASET_REGISTRY.register("btad")
class BTADDataset(BaseAnomalyDataset):
    """
    BeanTech Anomaly Detection (BTAD) Dataset Loader (V7.4).
    Supports deterministic 4-partition splitting (`train`, `val_calibration`,
    `val_tuning`, `test`) with consistent provenance metadata.
    """
    def __init__(
        self,
        root_dir: str,
        category: str = "01",
        split: str = "train",
        val_ratio: float = 0.2,
        tuning_ratio: float = 0.2,
        seed: int = 42,
        image_size: int = 518,
    ):
        samples = self._load_samples(root_dir, category, val_ratio, tuning_ratio, seed)
        filtered = [s for s in samples if s.split == split]
        self.split_protocol = "deterministic_4partition"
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
    ) -> List[ImageSample]:
        cat_dir = os.path.join(root_dir, category)
        if not os.path.exists(cat_dir):
            raise FileNotFoundError(f"BTAD category directory not found: {cat_dir}")

        samples: List[ImageSample] = []
        rng = random.Random(seed)

        # Train ok -> train vs val_calibration
        train_ok_dir = os.path.join(cat_dir, "train", "ok")
        if os.path.exists(train_ok_dir):
            train_files = sorted(f for f in glob.glob(os.path.join(train_ok_dir, "*.*")) if f.lower().endswith(VALID_EXTS))
            rng.shuffle(train_files)
            n_val = max(1, int(len(train_files) * val_ratio)) if len(train_files) >= 4 else (1 if len(train_files) >= 2 else 0)
            val_files = set(train_files[:n_val])

            for p in sorted(train_files):
                with Image.open(p) as img:
                    w, h = img.size
                img_id = os.path.splitext(os.path.basename(p))[0]
                split_tag = "val_calibration" if p in val_files else "train"
                samples.append(ImageSample(
                    image_path=p,
                    mask_path=None,
                    category=category,
                    split=split_tag,
                    is_anomaly=False,
                    defect_type="ok",
                    width=w,
                    height=h,
                    image_id=f"btad_{category}_{split_tag}_{img_id}",
                    split_protocol="deterministic_4partition",
                ))

        # Test ok -> val_tuning vs test
        test_ok_dir = os.path.join(cat_dir, "test", "ok")
        if os.path.exists(test_ok_dir):
            ok_files = sorted(f for f in glob.glob(os.path.join(test_ok_dir, "*.*")) if f.lower().endswith(VALID_EXTS))
            n_tune = max(1, int(len(ok_files) * tuning_ratio)) if len(ok_files) >= 4 else 0
            tune_set = set(ok_files[:n_tune])
            for p in ok_files:
                with Image.open(p) as img:
                    w, h = img.size
                img_id = os.path.splitext(os.path.basename(p))[0]
                sp = "val_tuning" if p in tune_set else "test"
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
                    split_protocol="deterministic_4partition",
                ))

        # Test ko -> val_tuning vs test
        test_ko_dir = os.path.join(cat_dir, "test", "ko")
        gt_dir = os.path.join(cat_dir, "ground_truth", "ko")
        if os.path.exists(test_ko_dir):
            ko_files = sorted(f for f in glob.glob(os.path.join(test_ko_dir, "*.*")) if f.lower().endswith(VALID_EXTS))
            n_tune = max(1, int(len(ko_files) * tuning_ratio)) if len(ko_files) >= 4 else 0
            tune_set = set(ko_files[:n_tune])
            for p in ko_files:
                with Image.open(p) as img:
                    w, h = img.size
                img_id = os.path.splitext(os.path.basename(p))[0]
                mask_path = os.path.join(gt_dir, f"{img_id}.png")
                if not os.path.exists(mask_path):
                    mask_path = os.path.join(gt_dir, f"{img_id}.bmp")
                sp = "val_tuning" if p in tune_set else "test"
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
                    split_protocol="deterministic_4partition",
                ))

        return samples
