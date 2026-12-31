#!/usr/bin/env python3
"""VISTA-VLM V8.2 Checkpoint Evaluator on Locked Canonical Shared Benchmark."""
from __future__ import annotations

import argparse
import json
import os
import sys
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_auc_score
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from vista_vlm.cloud.runtime import write_json_atomic
from vista_vlm.data.visa import VISA_CATEGORIES, VisADataset
from vista_vlm.evaluation.metrics import compute_image_metrics, compute_pixel_metrics
from vista_vlm.models.tracks import VISTAFullDetector
from vista_vlm.utils.provenance import compute_file_sha256

CAT_TO_IDX = {"generic": 0, **{c: i + 1 for i, c in enumerate(VISA_CATEGORIES)}}


def _tune_pix_thr(masks: np.ndarray, maps: np.ndarray) -> float:
    yt = (masks.reshape(-1) > 0.5).astype(int)
    yp = maps.reshape(-1).astype(np.float32)
    if len(yt) > 500_000:
        idx = np.random.RandomState(42).choice(len(yt), 500_000, replace=False)
        yt, yp = yt[idx], yp[idx]
    if len(np.unique(yt)) < 2:
        return float(np.median(yp))
    pr, rc, th = precision_recall_curve(yt, yp)
    f1 = 2.0 * pr * rc / (pr + rc + 1e-8)
    bi = int(np.argmax(f1))
    return float(th[bi]) if bi < len(th) else float(np.median(yp))


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a V8.2 VISTA-Full checkpoint on canonical test samples.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--canonical-manifest", default="data/manifests/real/visa_v8_2_canonical_benchmark.json")
    parser.add_argument("--data-root", default="data/real/visa")
    parser.add_argument("--memory-bank-dir", default="checkpoints/v8_1")
    parser.add_argument("--output", default=None)
    parser.add_argument("--offline-only", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = payload.get("training_config", {}).get("model", {})

    model = VISTAFullDetector(
        image_size=int(cfg.get("image_size", 518)),
        coreset_max_patches=int(cfg.get("coreset_max_patches", 4000)),
        pretrained=True,
        backbone_offline_only=bool(args.offline_only),
        use_highres_skip=bool(cfg.get("use_highres_skip", True)),
        use_fpn_skip=bool(cfg.get("use_fpn_multiscale_skip", True)),
        use_category_conditioning=bool(cfg.get("use_category_conditioning", True)),
        memory_guide_layers=list(cfg.get("memory_guide_layers", [0, 1, 2])),
    ).to(device)
    model.load_state_dict(payload["model_state_dict"], strict=False)
    for cat in VISA_CATEGORIES:
        p = os.path.join(args.memory_bank_dir, f"vista_memory_{cat}_s42.pt")
        if os.path.isfile(p):
            mb = torch.load(p, map_location="cpu", weights_only=False)
            rs = dict(mb.get("ref_stats", {}))
            if "min" not in rs:
                rs["min"] = 0.0
            if "scale_range" not in rs:
                rs["scale_range"] = max(1e-4, (float(rs.get("p99", 0.5)) - float(rs.get("min", 0.0))) * 1.5)
            model.register_category_memory_bank(CAT_TO_IDX[cat], mb["memory_bank"].float(), rs)
    model.eval()

    with open(args.canonical_manifest, "r", encoding="utf-8") as f:
        canon = json.load(f)
    allowed_test = set(canon["test_sample_ids"])

    per_cat = {}
    all_yt, all_ys, all_m, all_p = [], [], [], []
    for cat in VISA_CATEGORIES:
        tu_ds = VisADataset(args.data_root, category=cat, split="val_tuning", protocol="5partition", seed=42, image_size=518)
        te_ds = VisADataset(args.data_root, category=cat, split="test", protocol="5partition", seed=42, image_size=518)
        te_idx = [i for i, s in enumerate(te_ds.samples) if s.image_id in allowed_test]
        tu_m, tu_p = [], []
        with torch.inference_mode():
            for b in DataLoader(tu_ds, batch_size=1):
                o = model(b["image"].to(device), category_ids=torch.tensor([CAT_TO_IDX[cat]], device=device))
                tu_m.append(b["mask"].squeeze(1).numpy().astype(np.uint8))
                tu_p.append(o["anomaly_map"].squeeze(1).float().cpu().numpy().astype(np.float32))
        pt = _tune_pix_thr(np.concatenate(tu_m, 0), np.concatenate(tu_p, 0))
        ym, pm, ys, yl = [], [], [], []
        with torch.inference_mode():
            for i in te_idx:
                b = te_ds[i]
                o = model(b["image"].unsqueeze(0).to(device), category_ids=torch.tensor([CAT_TO_IDX[cat]], device=device))
                ym.append(b["mask"].squeeze().numpy().astype(np.uint8))
                pm.append(o["anomaly_map"].squeeze().float().cpu().numpy().astype(np.float32))
                ys.append(float(o["image_score"].float().item()))
                yl.append(int(b["label"]))
        ym_a, pm_a, ys_a, yl_a = np.stack(ym, 0), np.stack(pm, 0), np.asarray(ys), np.asarray(yl)
        px = compute_pixel_metrics(ym_a, pm_a, threshold=pt)
        im = compute_image_metrics(yl_a, ys_a)
        per_cat[cat] = {"n_test": len(te_idx), "image_auroc": im["auroc"], **px}
        all_yt.extend(yl); all_ys.extend(ys); all_m.append(ym_a); all_p.append(pm_a)

    report = {
        "schema_version": "8.2.0",
        "checkpoint": args.checkpoint,
        "checkpoint_sha256": compute_file_sha256(args.checkpoint),
        "test_sample_ids_sha256": canon["test_sample_ids_sha256"],
        "macro_image_auroc": round(float(np.mean([v["image_auroc"] for v in per_cat.values() if v["image_auroc"] is not None])), 4),
        "macro_pixel_auroc": round(float(np.mean([v["pixel_auroc"] for v in per_cat.values() if v["pixel_auroc"] is not None])), 4),
        "macro_aupro": round(float(np.mean([v["aupro"] for v in per_cat.values() if v["aupro"] is not None])), 4),
        "macro_iou": round(float(np.mean([v["iou"] for v in per_cat.values() if v["iou"] is not None])), 4),
        "macro_dice": round(float(np.mean([v["dice"] for v in per_cat.values() if v["dice"] is not None])), 4),
        "per_category": per_cat,
    }
    if args.output:
        write_json_atomic(args.output, report)
    print(json.dumps({k: v for k, v in report.items() if k != "per_category"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
