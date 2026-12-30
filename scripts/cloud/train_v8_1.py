#!/usr/bin/env python3
"""
VISTA-VLM V8.1 Cross-Platform Unified Multi-Category Training Script.
=====================================================================
Runs identically on:
  - Google Colab G4 (RTX PRO 6000 Blackwell, BF16/FP16/FP32)
  - Kaggle Notebooks (T4 / T4x2, FP16)
  - Local NVIDIA RTX 2050 (4 GB VRAM, FP16)
  - CPU fallback (FP32)

Features:
  - Atomic crash-safe resumable checkpoints (`last.ckpt`, `best.ckpt`)
  - Complete RNG/optimizer/scheduler/scaler/manifest/provenance persistence
  - Unified multi-category training across all 12 VisA categories with
    category conditioning, FPN HighResRGBSkipEncoder, optional LoRA or
    partial DINOv2 fine-tuning, and fixed neural-direct segmentation loss
  - Synthetic tiny-defect augmentations strictly in training (never val/test)
  - Real `val_select` validation (normal + defective) for best-epoch selection
  - Clean `training_history.json`, `validation_history.json`, `environment.json`,
    and `artifact_manifest.json` outputs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch.utils.data import Dataset, DataLoader
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from vista_vlm.cloud.runtime import (
    build_artifact_manifest,
    detect_runtime_environment,
    load_resumable_checkpoint,
    save_atomic_checkpoint,
    select_training_profile,
    write_json_atomic,
)
from vista_vlm.data.splits import SplitGuard
from vista_vlm.data.synthetic import SyntheticAnomalyGenerator
from vista_vlm.data.transforms import VISTATransform, denormalize_image
from vista_vlm.data.visa import VISA_CATEGORIES, VisADataset
from vista_vlm.evaluation.metrics import compute_image_metrics, compute_pixel_metrics
from vista_vlm.models.tracks import VISTAFullDetector
from vista_vlm.training.trainer import set_deterministic_seed
from vista_vlm.utils.provenance import compute_file_sha256

CAT_TO_IDX: Dict[str, int] = {"generic": 0, **{c: i + 1 for i, c in enumerate(VISA_CATEGORIES)}}


class MultiCategoryVisADataset(Dataset):
    """Wraps normal-only train subsets across multiple VisA categories with category indices."""
    def __init__(
        self,
        root_dir: str,
        categories: List[str],
        split: str,
        max_per_cat: Optional[int],
        seed: int = 42,
        image_size: int = 518,
        protocol: str = "5partition",
        balanced_val: bool = False,
    ):
        self.items = []
        self.cat_indices: List[int] = []
        self.cat_names: List[str] = []
        self.sample_ids: List[str] = []
        for cat in categories:
            ds = VisADataset(root_dir, category=cat, split=split, protocol=protocol, seed=seed, image_size=image_size)
            if balanced_val and max_per_cat is not None:
                n_idx = [i for i, s in enumerate(ds.samples) if not s.is_anomaly][:max_per_cat]
                a_idx = [i for i, s in enumerate(ds.samples) if s.is_anomaly][:max_per_cat]
                chosen = n_idx + a_idx
            elif max_per_cat is not None and len(ds) > max_per_cat:
                chosen = np.linspace(0, len(ds) - 1, num=max_per_cat, dtype=int).tolist()
            else:
                chosen = list(range(len(ds)))
            cidx = CAT_TO_IDX.get(cat, 0)
            for idx in chosen:
                self.items.append((ds, idx))
                self.cat_indices.append(cidx)
                self.cat_names.append(cat)
                self.sample_ids.append(ds.samples[idx].image_id)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        ds, idx = self.items[i]
        b = ds[idx]
        b["cat_idx"] = torch.tensor(self.cat_indices[i], dtype=torch.long)
        b["category"] = self.cat_names[i]
        return b


def _compute_grad_norm(params: List[torch.nn.Parameter]) -> float:
    total = 0.0
    for p in params:
        if p.grad is not None:
            n = float(p.grad.detach().float().norm(2).item())
            if math.isfinite(n):
                total += n * n
    return math.sqrt(total)


def _eval_validation(
    model: VISTAFullDetector,
    loader: DataLoader,
    device: str,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    loss_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    model.eval()
    val_losses, val_seg, val_img, y_true, y_score = [], [], [], [], []
    masks_list, maps_list, cats_list = [], [], []
    with torch.inference_mode():
        for b in loader:
            x = b["image"].to(device)
            m = b["mask"].to(device)
            y = b["label"].float().to(device)
            cat_idx = b["cat_idx"].to(device)
            with torch.amp.autocast("cuda", enabled=amp_enabled and device.startswith("cuda"), dtype=amp_dtype):
                out = model(x, category_ids=cat_idx, return_aux=False)
                losses = model.compute_loss(
                    out, m, y,
                    lambda_dice=float(loss_cfg.get("lambda_dice", 0.8)),
                    lambda_focal_tversky=float(loss_cfg.get("lambda_focal_tversky", 0.6)),
                    lambda_boundary=float(loss_cfg.get("lambda_boundary", 0.5)),
                    lambda_aux=0.0,
                    lambda_image=float(loss_cfg.get("lambda_image", 0.6)),
                    lambda_fused=float(loss_cfg.get("lambda_fused", 0.25)),
                )
            val_losses.append(float(losses["loss_total"].item()))
            val_seg.append(float(losses["loss_seg"].item()))
            val_img.append(float(losses["loss_image"].item()))
            y_true.extend(y.int().cpu().tolist())
            y_score.extend(out["image_score"].float().cpu().tolist())
            masks_list.append(m.squeeze(1).cpu().numpy().astype(np.uint8))
            maps_list.append(out["anomaly_map"].squeeze(1).float().cpu().numpy().astype(np.float32))
            cats_list.extend(list(b["category"]))

    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=np.float32)
    per_cat_auc = []
    for c in sorted(set(cats_list)):
        idx = [i for i, cc in enumerate(cats_list) if cc == c]
        if len(np.unique(yt[idx])) == 2:
            per_cat_auc.append(float(roc_auc_score(yt[idx], ys[idx])))
    macro_auc = float(np.mean(per_cat_auc)) if per_cat_auc else (float(roc_auc_score(yt, ys)) if len(np.unique(yt)) == 2 else 0.0)

    # Pixel-level quick metrics
    m_arr = np.concatenate(masks_list, axis=0) if masks_list else np.empty((0, 518, 518), dtype=np.uint8)
    p_arr = np.concatenate(maps_list, axis=0) if maps_list else np.empty((0, 518, 518), dtype=np.float32)
    im_m = compute_image_metrics(yt, ys)
    # Fast pixel threshold on validation maps (subsample for speed)
    px_m = compute_pixel_metrics(m_arr, p_arr) if m_arr.sum() > 0 else {"pixel_auroc": None, "iou": None, "dice": None, "aupro": None}
    tiny_info = (px_m.get("defect_size_stratification") or {}).get("tiny (<0.1%)", {}) if m_arr.sum() > 0 else {}

    mean_loss = float(np.mean(val_losses)) if val_losses else float("inf")
    pix_auc = float(px_m["pixel_auroc"]) if px_m.get("pixel_auroc") is not None else 0.5
    dice_v = float(px_m["dice"]) if px_m.get("dice") is not None else 0.0
    composite = 0.45 * macro_auc + 0.30 * pix_auc + 0.25 * dice_v

    return {
        "val_loss": round(mean_loss, 5),
        "val_loss_seg": round(float(np.mean(val_seg)), 5) if val_seg else None,
        "val_loss_image": round(float(np.mean(val_img)), 5) if val_img else None,
        "val_macro_image_auroc": round(macro_auc, 4),
        "val_pooled_image_auroc": im_m["auroc"],
        "val_pixel_auroc": px_m.get("pixel_auroc"),
        "val_aupro": px_m.get("aupro"),
        "val_iou": px_m.get("iou"),
        "val_dice": px_m.get("dice"),
        "val_tiny_recall": tiny_info.get("detection_recall"),
        "val_tiny_iou": tiny_info.get("iou"),
        "val_composite": round(composite, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="VISTA-VLM V8.1 Cross-Platform Training Engine")
    parser.add_argument("--config", default="configs/training_v8_1.yaml")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--categories", default=None, help="Comma-separated category override.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--train-per-cat", type=int, default=None)
    parser.add_argument("--val-per-class", type=int, default=None)
    parser.add_argument("--precision", default=None, choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--use-highres-skip", type=int, default=None, choices=[0, 1])
    parser.add_argument("--use-fpn-skip", type=int, default=None, choices=[0, 1])
    parser.add_argument("--use-category-cond", type=int, default=None, choices=[0, 1])
    parser.add_argument("--unfreeze-last-n", type=int, default=None)
    parser.add_argument("--use-lora", type=int, default=None, choices=[0, 1])
    parser.add_argument("--lora-rank", type=int, default=None)
    parser.add_argument("--resume", default=None, help="Path to last.ckpt to resume from.")
    parser.add_argument("--offline-only", action="store_true")
    parser.add_argument("--run-name", default="vista_full_v8_1")
    parser.add_argument("--manifest-path", default="data/manifests/real/visa_v8_0_split_manifest.json")
    parser.add_argument("--skip-memory-bank", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Apply explicit CLI overrides
    m_cfg = cfg["model"]
    d_cfg = cfg["data"]
    l_cfg = cfg["loss"]
    o_cfg = cfg["optimization"]
    c_cfg = cfg["checkpointing"]

    data_root = args.data_root or d_cfg["root_dir"]
    cats = [c.strip() for c in args.categories.split(",") if c.strip()] if args.categories else list(d_cfg["categories"])
    epochs = args.epochs if args.epochs is not None else int(o_cfg["epochs"])
    seed = args.seed if args.seed is not None else int(o_cfg["seeds"][0])
    tr_per_cat = args.train_per_cat if args.train_per_cat is not None else int(d_cfg["train_samples_per_category"])
    val_per_class = args.val_per_class if args.val_per_class is not None else int(d_cfg["val_select_per_class"])
    req_prec = args.precision or cfg["precision"].get("mode", "auto")
    use_hr = bool(args.use_highres_skip) if args.use_highres_skip is not None else bool(m_cfg["use_highres_skip"])
    use_fpn = bool(args.use_fpn_skip) if args.use_fpn_skip is not None else bool(m_cfg.get("use_fpn_multiscale_skip", True))
    use_cat = bool(args.use_category_cond) if args.use_category_cond is not None else bool(m_cfg.get("use_category_conditioning", True))
    unfreeze_n = args.unfreeze_last_n if args.unfreeze_last_n is not None else int(m_cfg.get("unfreeze_last_n_blocks", 0))
    use_lora = bool(args.use_lora) if args.use_lora is not None else bool(m_cfg.get("use_lora", False))
    lora_rank = args.lora_rank if args.lora_rank is not None else int(m_cfg.get("lora_rank", 8))

    out_dir = args.output_dir or os.path.join(c_cfg["output_dir"], f"{args.run_name}_s{seed}")
    os.makedirs(out_dir, exist_ok=True)

    env = detect_runtime_environment(check_path=out_dir)
    profile = select_training_profile(
        env,
        effective_batch_size=int(o_cfg["effective_batch_size"]),
        requested_precision=req_prec,
    )
    device = profile["device"]
    amp_enabled = bool(profile["amp_enabled"] and device == "cuda")
    amp_dtype = torch.bfloat16 if profile["amp_dtype"] == "bf16" else (torch.float16 if profile["amp_dtype"] == "fp16" else torch.float32)
    if device == "cuda" and profile.get("allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    set_deterministic_seed(seed)
    write_json_atomic(os.path.join(out_dir, "environment.json"), {"environment": env, "training_profile": profile})

    print(f"=== VISTA-VLM V8.1 Training: {args.run_name} (seed={seed}) ===")
    print(f"  Device={device} tier={profile['tier']} dtype={profile['amp_dtype']} micro_bs={profile['micro_batch_size']} accum={profile['grad_accum_steps']}")
    print(f"  Categories ({len(cats)}): {cats}")

    # Load disjoint splits & enforce SplitGuard
    guard = SplitGuard(experiment_id=f"{args.run_name}_s{seed}")
    tr_ds = MultiCategoryVisADataset(data_root, cats, "train", tr_per_cat, seed=seed, image_size=int(m_cfg["image_size"]), protocol=d_cfg["split_protocol"])
    val_ds = MultiCategoryVisADataset(data_root, cats, "val_select", val_per_class, seed=seed, image_size=int(m_cfg["image_size"]), protocol=d_cfg["split_protocol"], balanced_val=True)
    guard.register_partition("train", tr_ds.sample_ids)
    guard.register_partition("val_select", val_ds.sample_ids)
    guard.assert_all_disjoint()
    guard.record_access("val_select", "architecture_selection")

    tr_loader = DataLoader(tr_ds, batch_size=profile["micro_batch_size"], shuffle=True, num_workers=profile["num_workers"])
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    model = VISTAFullDetector(
        image_size=int(m_cfg["image_size"]),
        coreset_max_patches=int(m_cfg["coreset_max_patches"]),
        pretrained=True,
        backbone_offline_only=bool(args.offline_only),
        scoring_mode=str(m_cfg["scoring_mode"]),
        memory_fusion_weight=float(m_cfg["memory_fusion_weight"]),
        use_highres_skip=use_hr,
        use_fpn_skip=use_fpn,
        use_category_conditioning=use_cat,
        num_categories=int(m_cfg.get("num_categories", 13)),
        category_embed_dim=int(m_cfg.get("category_embed_dim", 32)),
        learnable_fusion_gate=bool(m_cfg["learnable_fusion_gate"]),
        category="multi_category" if len(cats) > 1 else cats[0],
    ).to(device)

    # Fit shared nominal memory bank on train split BEFORE optimization
    if not args.skip_memory_bank and not args.resume:
        fit_subset = torch.utils.data.Subset(tr_ds, np.linspace(0, len(tr_ds) - 1, num=min(120, len(tr_ds)), dtype=int).tolist())
        fit_loader = DataLoader(fit_subset, batch_size=1, shuffle=False, num_workers=0)
        print(f"  Fitting nominal memory bank on {len(fit_subset)} train samples...", flush=True)
        model.core.fit_memory_bank(fit_loader, device=device, max_patches=int(m_cfg["coreset_max_patches"]), category="multi_category" if len(cats) > 1 else cats[0])

    # Optional partial fine-tuning or LoRA
    backbone_params: List[torch.nn.Parameter] = []
    lora_params: List[torch.nn.Parameter] = []
    if use_lora and hasattr(model, "enable_lora"):
        n_lora = model.enable_lora(rank=lora_rank, alpha=float(m_cfg.get("lora_alpha", 16.0)), last_n_blocks=int(m_cfg.get("lora_last_n_blocks", 4)))
        lora_params = [p for p in model.encoder.parameters() if p.requires_grad]
        print(f"  Enabled LoRA (rank={lora_rank}): {n_lora:,} trainable adapter params", flush=True)
    elif unfreeze_n > 0 and hasattr(model.encoder, "unfreeze_last_n_blocks"):
        n_bb = model.encoder.unfreeze_last_n_blocks(unfreeze_n)
        backbone_params = [p for p in model.encoder.parameters() if p.requires_grad]
        print(f"  Unfroze last {unfreeze_n} DINOv2 blocks: {n_bb:,} trainable backbone params", flush=True)

    enc_ids = {id(p) for p in model.encoder.parameters()}
    head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in enc_ids]
    pgroups = [{"params": head_params, "lr": float(o_cfg["lr"])}]
    if backbone_params:
        pgroups.append({"params": backbone_params, "lr": float(o_cfg["backbone_lr"])})
    if lora_params:
        pgroups.append({"params": lora_params, "lr": float(o_cfg.get("lora_lr", 2e-4))})

    trainable_total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable params: head={sum(p.numel() for p in head_params):,} total={trainable_total:,}", flush=True)

    optimizer = torch.optim.AdamW(pgroups, weight_decay=float(o_cfg["weight_decay"]))
    warmup_ep = int(o_cfg.get("warmup_epochs", 1))
    eta_min_ratio = float(o_cfg.get("eta_min_ratio", 0.05))

    def _lr_lambda(ep_idx: int) -> float:
        if warmup_ep > 0 and ep_idx < warmup_ep:
            return float(ep_idx + 1) / float(warmup_ep)
        prog = float(ep_idx - warmup_ep) / max(1.0, float(epochs - warmup_ep))
        return eta_min_ratio + (1.0 - eta_min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    use_grad_scaler = amp_enabled and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda") if use_grad_scaler else None

    start_epoch = 1
    global_step = 0
    best_metric = -float("inf")
    best_epoch = 0
    best_val_dict: Dict[str, Any] = {}
    training_history: List[Dict[str, Any]] = []
    validation_history: List[Dict[str, Any]] = []

    manifest_sha = compute_file_sha256(args.manifest_path) or "unknown"
    resolved_cfg = dict(cfg)
    resolved_cfg["_overrides"] = {
        "categories": cats, "epochs": epochs, "seed": seed,
        "train_per_cat": tr_per_cat, "val_per_class": val_per_class,
        "use_highres_skip": use_hr, "use_fpn_skip": use_fpn,
        "use_category_cond": use_cat, "unfreeze_last_n": unfreeze_n,
        "use_lora": use_lora, "lora_rank": lora_rank,
        "amp_dtype": profile["amp_dtype"],
    }

    if args.resume and os.path.isfile(args.resume):
        print(f"  Resuming from {args.resume}...", flush=True)
        r_info = load_resumable_checkpoint(args.resume, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler, device=device)
        start_epoch = r_info["epoch"] + 1
        global_step = r_info["global_step"]
        best_val_dict = r_info["best_val_metrics"] or {}
        best_metric = float(best_val_dict.get("val_composite", -float("inf")))
        th_path = os.path.join(out_dir, "training_history.json")
        vh_path = os.path.join(out_dir, "validation_history.json")
        if os.path.isfile(th_path):
            training_history = json.load(open(th_path, "r", encoding="utf-8")).get("epochs", [])
        if os.path.isfile(vh_path):
            validation_history = json.load(open(vh_path, "r", encoding="utf-8")).get("epochs", [])
        print(f"  Resumed at epoch {start_epoch} (global_step={global_step}, best_composite={best_metric:.4f})", flush=True)

    synth = SyntheticAnomalyGenerator(
        anomaly_prob=float(d_cfg.get("anomaly_prob", 0.65)),
        tiny_defect_prob=float(d_cfg.get("tiny_defect_prob", 0.45)),
        seed=seed,
    )
    tf_train = VISTATransform(image_size=int(m_cfg["image_size"]), is_training=True)
    accum = int(profile["grad_accum_steps"])
    max_gnorm = float(o_cfg.get("max_grad_norm", 5.0))
    patience = int(o_cfg.get("early_stopping_patience", 4))
    stale_epochs = 0
    t_run_start = time.perf_counter()

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for ep in range(start_epoch, epochs + 1):
        te0 = time.perf_counter()
        model.train(True)
        if not backbone_params and not lora_params:
            model.encoder.eval()
        optimizer.zero_grad(set_to_none=True)
        tr_losses, tr_seg, tr_img, tr_bdy, tr_ftv, gnorms = [], [], [], [], [], []
        all_train_params = [p for p in model.parameters() if p.requires_grad]

        for bi, b in enumerate(tr_loader):
            bsz = b["image"].shape[0]
            xs, ms, ys = [], [], []
            for j in range(bsz):
                img_u8 = denormalize_image(b["image"][j])
                pert, gt_m, is_anom = synth(img_u8)
                x_t, m_t = tf_train(pert, gt_m)
                xs.append(x_t)
                ms.append(m_t)
                ys.append(1.0 if is_anom else 0.0)
            x_batch = torch.stack(xs, dim=0).to(device)
            m_batch = torch.stack(ms, dim=0).to(device)
            y_batch = torch.tensor(ys, dtype=torch.float32, device=device)
            cat_idx = b["cat_idx"].to(device)

            with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                out = model(x_batch, category_ids=cat_idx, return_aux=True)
                losses = model.compute_loss(
                    out, m_batch, y_batch,
                    lambda_dice=float(l_cfg.get("lambda_dice", 0.8)),
                    lambda_focal_tversky=float(l_cfg.get("lambda_focal_tversky", 0.6)),
                    lambda_boundary=float(l_cfg.get("lambda_boundary", 0.5)),
                    lambda_aux=float(l_cfg.get("lambda_aux", 0.3)),
                    lambda_image=float(l_cfg.get("lambda_image", 0.6)),
                    lambda_fused=float(l_cfg.get("lambda_fused", 0.25)),
                )
                loss = losses["loss_total"] / accum

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (bi + 1) % accum == 0 or (bi + 1) == len(tr_loader):
                if scaler is not None:
                    scaler.unscale_(optimizer)
                gn = _compute_grad_norm(all_train_params)
                torch.nn.utils.clip_grad_norm_(all_train_params, max_gnorm)
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                gnorms.append(gn)
                global_step += 1

            tr_losses.append(float(losses["loss_total"].detach().item()))
            tr_seg.append(float(losses["loss_seg"].detach().item()))
            tr_img.append(float(losses["loss_image"].detach().item()))
            tr_bdy.append(float(losses["loss_boundary"].detach().item()))
            tr_ftv.append(float(losses.get("loss_focal_tversky", torch.tensor(0.0)).detach().item()))

        scheduler.step()
        val_metrics = _eval_validation(model, val_loader, device, amp_enabled, amp_dtype, l_cfg)
        ep_dur = round(time.perf_counter() - te0, 2)
        gate_val = round(float(torch.sigmoid(model.gate_logit).detach().cpu().item()), 4)

        tr_row = {
            "epoch": ep,
            "global_step": global_step,
            "train_loss": round(float(np.mean(tr_losses)), 5),
            "train_loss_seg": round(float(np.mean(tr_seg)), 5),
            "train_loss_image": round(float(np.mean(tr_img)), 5),
            "train_loss_boundary": round(float(np.mean(tr_bdy)), 5),
            "train_loss_focal_tversky": round(float(np.mean(tr_ftv)), 5),
            "grad_norm_mean": round(float(np.mean(gnorms)), 4) if gnorms else 0.0,
            "grad_norm_max": round(float(np.max(gnorms)), 4) if gnorms else 0.0,
            "lr": round(float(optimizer.param_groups[0]["lr"]), 7),
            "learned_memory_gate": gate_val,
            "duration_s": ep_dur,
        }
        val_row = {"epoch": ep, **val_metrics, "learned_memory_gate": gate_val}
        training_history.append(tr_row)
        validation_history.append(val_row)

        score = float(val_metrics["val_composite"])
        is_best = score > best_metric + float(o_cfg.get("early_stopping_min_delta", 5e-4))
        if is_best:
            best_metric = score
            best_epoch = ep
            best_val_dict = val_row
            stale_epochs = 0
            save_atomic_checkpoint(
                os.path.join(out_dir, "best.ckpt"),
                model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
                epoch=ep, global_step=global_step, seed=seed,
                training_config=resolved_cfg, dataset_manifest_sha256=manifest_sha,
                best_val_metrics=best_val_dict, hardware_env=env,
            )
        else:
            stale_epochs += 1

        save_atomic_checkpoint(
            os.path.join(out_dir, "last.ckpt"),
            model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
            epoch=ep, global_step=global_step, seed=seed,
            training_config=resolved_cfg, dataset_manifest_sha256=manifest_sha,
            best_val_metrics=best_val_dict, hardware_env=env,
        )
        write_json_atomic(os.path.join(out_dir, "training_history.json"), {"run_name": args.run_name, "seed": seed, "epochs": training_history})
        write_json_atomic(os.path.join(out_dir, "validation_history.json"), {"run_name": args.run_name, "seed": seed, "epochs": validation_history})

        print(
            f"  Ep {ep:02d}/{epochs:02d} ({ep_dur:.1f}s) | tr={tr_row['train_loss']:.4f} (seg={tr_row['train_loss_seg']:.4f} img={tr_row['train_loss_image']:.4f}) "
            f"| val_loss={val_row['val_loss']:.4f} macro_auc={val_row['val_macro_image_auroc']:.4f} "
            f"pix_auc={val_row['val_pixel_auroc']} dice={val_row['val_dice']} comp={score:.4f} gate={gate_val:.3f}{' *BEST*' if is_best else ''}",
            flush=True,
        )
        if stale_epochs >= patience:
            print(f"  Early stopping triggered at epoch {ep} (patience={patience}).", flush=True)
            break

    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if device == "cuda" else None
    total_dur = round(time.perf_counter() - t_run_start, 2)
    summary = {
        "run_name": args.run_name,
        "seed": seed,
        "categories": cats,
        "epochs_completed": len(training_history),
        "best_epoch": best_epoch,
        "best_val_metrics": best_val_dict,
        "trainable_params": trainable_total,
        "peak_vram_mb": peak_vram,
        "total_duration_s": total_dur,
        "device": device,
        "amp_dtype": profile["amp_dtype"],
        "split_guard": guard.to_dict(),
        "best_ckpt_sha256": compute_file_sha256(os.path.join(out_dir, "best.ckpt")),
        "last_ckpt_sha256": compute_file_sha256(os.path.join(out_dir, "last.ckpt")),
    }
    write_json_atomic(os.path.join(out_dir, "run_summary.json"), summary)
    build_artifact_manifest(out_dir, extra={"run_name": args.run_name, "seed": seed, "total_duration_s": total_dur})
    print(f"=== Completed {args.run_name} in {total_dur}s | best_ep={best_epoch} | best_comp={best_metric:.4f} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
