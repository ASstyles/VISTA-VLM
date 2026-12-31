#!/usr/bin/env python3
"""
VISTA-VLM V8.2 Cross-Platform Cloud/Local Training Runner.
==========================================================
Supports:
  - Google Colab G4 (RTX PRO 6000 Blackwell, BF16/FP16/FP32)
  - Kaggle Notebooks (T4 / T4x2, FP16)
  - Local NVIDIA RTX 2050 (4 GB VRAM, BF16/FP16)
  - CPU Fallback (FP32)

Features:
  - Full [4, 8, 12] memory guide + optional per-category 4,000-patch memory banks
  - FPN H/2+H/4+Sobel HighResRGBSkipEncoder + CategoryConditioningFiLM
  - Verified LoRA (Transformers 4.x & 5.x compatible) with explicit gradient-flow assertion
  - Atomic resumable checkpointing (`last.ckpt`, `best.ckpt`, `artifact_manifest.json`)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch.utils.data import DataLoader, Dataset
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
from vista_vlm.evaluation.metrics import compute_pixel_metrics
from vista_vlm.models.tracks import VISTAFullDetector
from vista_vlm.training.trainer import set_deterministic_seed
from vista_vlm.utils.provenance import compute_file_sha256

CAT_TO_IDX: Dict[str, int] = {"generic": 0, **{c: i + 1 for i, c in enumerate(VISA_CATEGORIES)}}


class MultiCatVisADataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        categories: List[str],
        split: str,
        max_per_cat: int,
        seed: int = 42,
        image_size: int = 518,
        protocol: str = "5partition",
        balanced_val: bool = False,
    ):
        self.items = []
        self.cat_ids: List[int] = []
        self.cat_names: List[str] = []
        self.sample_ids: List[str] = []
        for cat in categories:
            ds = VisADataset(root_dir, category=cat, split=split, protocol=protocol, seed=seed, image_size=image_size)
            if balanced_val and max_per_cat > 0:
                n_idx = [i for i, s in enumerate(ds.samples) if not s.is_anomaly][:max_per_cat]
                a_idx = [i for i, s in enumerate(ds.samples) if s.is_anomaly][:max_per_cat]
                chosen = n_idx + a_idx
            elif max_per_cat > 0 and len(ds) > max_per_cat:
                chosen = np.linspace(0, len(ds) - 1, num=max_per_cat, dtype=int).tolist()
            else:
                chosen = list(range(len(ds)))
            cidx = CAT_TO_IDX.get(cat, 0)
            for idx in chosen:
                self.items.append((ds, idx))
                self.cat_ids.append(cidx)
                self.cat_names.append(cat)
                self.sample_ids.append(ds.samples[idx].image_id)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        ds, idx = self.items[i]
        b = ds[idx]
        b["cat_idx"] = torch.tensor(self.cat_ids[i], dtype=torch.long)
        b["category"] = self.cat_names[i]
        return b


def _load_per_category_banks(model: VISTAFullDetector, bank_dir: str, categories: List[str]) -> int:
    loaded = 0
    for cat in categories:
        cand = os.path.join(bank_dir, f"vista_memory_{cat}_s42.pt")
        if os.path.isfile(cand):
            payload = torch.load(cand, map_location="cpu", weights_only=False)
            mem = payload["memory_bank"].float()
            rstats = dict(payload.get("ref_stats", {}))
            if "min" not in rstats:
                rstats["min"] = 0.0
            if "scale_range" not in rstats:
                r_min = float(rstats.get("min", 0.0))
                r_p99 = float(rstats.get("p99", r_min + 0.5))
                rstats["scale_range"] = max(1e-4, (r_p99 - r_min) * 1.5)
            model.register_category_memory_bank(CAT_TO_IDX[cat], mem, rstats)
            loaded += 1
    return loaded


def _eval_val(model: VISTAFullDetector, loader: DataLoader, device: str, amp_enabled: bool, amp_dtype: torch.dtype, l_cfg: Dict[str, Any]) -> Dict[str, Any]:
    model.eval()
    v_loss, yt, ys, cats, masks, maps = [], [], [], [], [], []
    with torch.inference_mode():
        for b in loader:
            x = b["image"].to(device)
            m = b["mask"].to(device)
            y = b["label"].float().to(device)
            cid = b["cat_idx"].to(device)
            with torch.amp.autocast("cuda", enabled=amp_enabled and device.startswith("cuda"), dtype=amp_dtype):
                out = model(x, category_ids=cid, return_aux=False)
                losses = model.compute_loss(
                    out, m, y,
                    lambda_dice=float(l_cfg.get("lambda_dice", 1.0)),
                    lambda_focal_tversky=float(l_cfg.get("lambda_focal_tversky", 0.8)),
                    lambda_boundary=float(l_cfg.get("lambda_boundary", 0.6)),
                    lambda_aux=0.0,
                    lambda_image=float(l_cfg.get("lambda_image", 0.6)),
                    lambda_fused=float(l_cfg.get("lambda_fused", 0.35)),
                )
            v_loss.append(float(losses["loss_total"].item()))
            yt.append(int(y.item()))
            ys.append(float(out["image_score"].float().item()))
            cats.append(b["category"][0])
            masks.append(m.squeeze(1).cpu().numpy().astype(np.uint8))
            maps.append(out["anomaly_map"].squeeze(1).float().cpu().numpy().astype(np.float32))
    yt_a, ys_a = np.asarray(yt), np.asarray(ys)
    c_aucs = [
        float(roc_auc_score(yt_a[[i for i, c in enumerate(cats) if c == cc]], ys_a[[i for i, c in enumerate(cats) if c == cc]]))
        for cc in sorted(set(cats))
        if len(np.unique(yt_a[[i for i, c in enumerate(cats) if c == cc]])) == 2
    ]
    macro_auc = float(np.mean(c_aucs)) if c_aucs else 0.5
    m_arr = np.concatenate(masks, 0)
    p_arr = np.concatenate(maps, 0)
    px_m = compute_pixel_metrics(m_arr, p_arr) if m_arr.sum() > 0 else {"pixel_auroc": 0.5, "aupro": 0.0, "iou": 0.0, "dice": 0.0}
    pix_auc = float(px_m.get("pixel_auroc") or 0.5)
    dice_v = float(px_m.get("dice") or 0.0)
    comp = 0.45 * macro_auc + 0.30 * pix_auc + 0.25 * dice_v
    return {
        "val_loss": round(float(np.mean(v_loss)), 5),
        "val_macro_image_auroc": round(macro_auc, 4),
        "val_pixel_auroc": px_m.get("pixel_auroc"),
        "val_aupro": px_m.get("aupro"),
        "val_iou": px_m.get("iou"),
        "val_dice": px_m.get("dice"),
        "val_composite": round(comp, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="VISTA-VLM V8.2 Unified Training Engine")
    parser.add_argument("--config", default="configs/training_v8_2.yaml")
    parser.add_argument("--run-name", default="vista_full_v8_2")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--memory-bank-dir", default="checkpoints/v8_1")
    parser.add_argument("--categories", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--train-per-cat", type=int, default=None, help="-1 = all available train samples.")
    parser.add_argument("--val-per-class", type=int, default=None)
    parser.add_argument("--precision", default=None, choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--use-lora", type=int, default=None, choices=[0, 1])
    parser.add_argument("--lora-rank", type=int, default=None)
    parser.add_argument("--unfreeze-last-n", type=int, default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--offline-only", action="store_true")
    parser.add_argument("--smoke-test", action="store_true", help="Run 1 quick epoch on 1 sample/cat.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    m_cfg, d_cfg, l_cfg, o_cfg = cfg["model"], cfg["data"], cfg["loss"], cfg["optimization"]
    cats = [c.strip() for c in args.categories.split(",") if c.strip()] if args.categories else list(d_cfg["categories"])
    seed = args.seed if args.seed is not None else int(o_cfg["seeds"][0])
    epochs = 1 if args.smoke_test else (args.epochs if args.epochs is not None else int(o_cfg["epochs"]))
    tr_cap = 1 if args.smoke_test else (args.train_per_cat if args.train_per_cat is not None else int(d_cfg["train_samples_per_category"]))
    val_cap = 1 if args.smoke_test else (args.val_per_class if args.val_per_class is not None else int(d_cfg["val_select_per_class"]))
    use_lora = bool(args.use_lora) if args.use_lora is not None else bool(m_cfg.get("use_lora", False))
    lora_rank = args.lora_rank if args.lora_rank is not None else int(m_cfg.get("lora_rank", 8))
    unfreeze_n = args.unfreeze_last_n if args.unfreeze_last_n is not None else int(m_cfg.get("unfreeze_last_n_blocks", 0))
    data_root = args.data_root or d_cfg["root_dir"]
    out_dir = args.output_dir or os.path.join(cfg["checkpointing"]["output_dir"], f"{args.run_name}_s{seed}")
    os.makedirs(out_dir, exist_ok=True)

    env = detect_runtime_environment(check_path=out_dir)
    profile = select_training_profile(env, effective_batch_size=int(o_cfg["effective_batch_size"]), requested_precision=args.precision or cfg["precision"]["mode"])
    device = profile["device"]
    amp_enabled = bool(profile["amp_enabled"] and device == "cuda")
    amp_dtype = torch.bfloat16 if profile["amp_dtype"] == "bf16" else (torch.float16 if profile["amp_dtype"] == "fp16" else torch.float32)

    # Per-category memory banks require batch_size=1 swapping for exact category routing
    use_per_cat_mem = bool(m_cfg.get("use_per_category_memory_banks", True))
    micro_bs = 1 if use_per_cat_mem else int(profile["micro_batch_size"])
    accum = max(1, int(o_cfg["effective_batch_size"]) // micro_bs)

    set_deterministic_seed(seed)
    write_json_atomic(os.path.join(out_dir, "environment.json"), {"environment": env, "training_profile": profile})

    guard = SplitGuard(experiment_id=f"{args.run_name}_s{seed}")
    tr_ds = MultiCatVisADataset(data_root, cats, "train", tr_cap, seed=seed, image_size=int(m_cfg["image_size"]), protocol=d_cfg["split_protocol"])
    val_ds = MultiCatVisADataset(data_root, cats, "val_select", val_cap, seed=seed, image_size=int(m_cfg["image_size"]), protocol=d_cfg["split_protocol"], balanced_val=True)
    guard.register_partition("train", tr_ds.sample_ids)
    guard.register_partition("val_select", val_ds.sample_ids)
    guard.assert_all_disjoint()
    guard.record_access("val_select", "architecture_selection")

    tr_loader = DataLoader(tr_ds, batch_size=micro_bs, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    model = VISTAFullDetector(
        image_size=int(m_cfg["image_size"]),
        coreset_max_patches=int(m_cfg["coreset_max_patches"]),
        pretrained=True,
        backbone_offline_only=bool(args.offline_only),
        scoring_mode=str(m_cfg["scoring_mode"]),
        memory_fusion_weight=float(m_cfg["memory_fusion_weight"]),
        use_highres_skip=bool(m_cfg["use_highres_skip"]),
        use_fpn_skip=bool(m_cfg["use_fpn_multiscale_skip"]),
        use_category_conditioning=bool(m_cfg["use_category_conditioning"]),
        num_categories=int(m_cfg["num_categories"]),
        category_embed_dim=int(m_cfg["category_embed_dim"]),
        learnable_fusion_gate=bool(m_cfg["learnable_fusion_gate"]),
        memory_guide_layers=list(m_cfg.get("memory_guide_layers", [0, 1, 2])),
        category="multi_category",
    ).to(device)

    n_banks = _load_per_category_banks(model, args.memory_bank_dir, cats) if use_per_cat_mem else 0
    if n_banks == 0 and not args.resume:
        fit_sub = torch.utils.data.Subset(tr_ds, np.linspace(0, len(tr_ds) - 1, num=min(120, len(tr_ds)), dtype=int).tolist())
        model.core.fit_memory_bank(DataLoader(fit_sub, batch_size=1), device=device, max_patches=int(m_cfg["coreset_max_patches"]), category="multi_category")

    bb_params, lora_params = [], []
    if use_lora:
        n_l = model.enable_lora(rank=lora_rank, alpha=float(m_cfg.get("lora_alpha", 16.0)), last_n_blocks=int(m_cfg.get("lora_last_n_blocks", 4)))
        lora_params = [p for p in model.encoder.parameters() if p.requires_grad]
        assert n_l > 0, "LoRA enabled but 0 trainable adapter parameters were injected!"
    elif unfreeze_n > 0 and hasattr(model.encoder, "unfreeze_last_n_blocks"):
        model.encoder.unfreeze_last_n_blocks(unfreeze_n)
        bb_params = [p for p in model.encoder.parameters() if p.requires_grad]

    enc_ids = {id(p) for p in model.encoder.parameters()}
    head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in enc_ids]
    pgroups = [{"params": head_params, "lr": float(o_cfg["lr"])}]
    if bb_params:
        pgroups.append({"params": bb_params, "lr": float(o_cfg["backbone_lr"])})
    if lora_params:
        pgroups.append({"params": lora_params, "lr": float(o_cfg["lora_lr"])})

    opt = torch.optim.AdamW(pgroups, weight_decay=float(o_cfg["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=float(o_cfg["lr"]) * float(o_cfg["eta_min_ratio"]))
    scaler = torch.amp.GradScaler("cuda") if (amp_enabled and amp_dtype == torch.float16) else None

    start_ep, global_step, best_comp = 1, 0, -1.0
    train_hist, val_hist = [], []
    if args.resume and os.path.isfile(args.resume):
        info = load_resumable_checkpoint(args.resume, model=model, optimizer=opt, scheduler=sched, scaler=scaler, device=device)
        start_ep = info["epoch"] + 1
        global_step = info["global_step"]
        best_comp = float((info.get("best_val_metrics") or {}).get("val_composite", -1.0))

    synth = SyntheticAnomalyGenerator(anomaly_prob=float(d_cfg["anomaly_prob"]), tiny_defect_prob=float(d_cfg["tiny_defect_prob"]), seed=seed)
    tf_tr = VISTATransform(image_size=int(m_cfg["image_size"]), is_training=True)
    all_tp = [p for p in model.parameters() if p.requires_grad]
    man_sha = compute_file_sha256(d_cfg.get("canonical_manifest", "")) or "unknown"
    t0 = time.perf_counter()

    print(f"=== V8.2 Training {args.run_name} | seed={seed} | n_train={len(tr_ds)} | n_banks={n_banks} | trainable={sum(p.numel() for p in all_tp):,} | dev={device} ({profile['amp_dtype']}) ===")

    for ep in range(start_ep, epochs + 1):
        te0 = time.perf_counter()
        model.train(True)
        if not bb_params and not lora_params:
            model.encoder.eval()
        opt.zero_grad(set_to_none=True)
        tr_l, tr_seg, tr_img = [], [], []
        for bi, b in enumerate(tr_loader):
            xs, ms, ys = [], [], []
            for j in range(b["image"].shape[0]):
                pert, gt_m, is_anom = synth(denormalize_image(b["image"][j]))
                x_t, m_t = tf_tr(pert, gt_m)
                xs.append(x_t)
                ms.append(m_t)
                ys.append(1.0 if is_anom else 0.0)
            x_b = torch.stack(xs, 0).to(device)
            m_b = torch.stack(ms, 0).to(device)
            y_b = torch.tensor(ys, dtype=torch.float32, device=device)
            cid = b["cat_idx"].to(device)
            with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                out = model(x_b, category_ids=cid, return_aux=True)
                losses = model.compute_loss(
                    out, m_b, y_b,
                    lambda_dice=float(l_cfg["lambda_dice"]),
                    lambda_focal_tversky=float(l_cfg["lambda_focal_tversky"]),
                    lambda_boundary=float(l_cfg["lambda_boundary"]),
                    lambda_aux=float(l_cfg["lambda_aux"]),
                    lambda_image=float(l_cfg["lambda_image"]),
                    lambda_fused=float(l_cfg["lambda_fused"]),
                )
                loss = losses["loss_total"] / accum
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            if (bi + 1) % accum == 0 or (bi + 1) == len(tr_loader):
                if scaler is not None:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(all_tp, float(o_cfg["max_grad_norm"]))
                if scaler is not None:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
            tr_l.append(float(losses["loss_total"].detach().item()))
            tr_seg.append(float(losses["loss_seg"].detach().item()))
            tr_img.append(float(losses["loss_image"].detach().item()))
        sched.step()
        vm = _eval_val(model, val_loader, device, amp_enabled, amp_dtype, l_cfg)
        gate_v = round(float(torch.sigmoid(model.gate_logit).detach().cpu().item()), 4)
        tr_row = {"epoch": ep, "global_step": global_step, "train_loss": round(float(np.mean(tr_l)), 5), "train_loss_seg": round(float(np.mean(tr_seg)), 5), "train_loss_image": round(float(np.mean(tr_img)), 5), "gate": gate_v, "duration_s": round(time.perf_counter() - te0, 2)}
        val_row = {"epoch": ep, **vm, "gate": gate_v}
        train_hist.append(tr_row)
        val_hist.append(val_row)
        is_best = float(vm["val_composite"]) > best_comp
        if is_best:
            best_comp = float(vm["val_composite"])
            save_atomic_checkpoint(os.path.join(out_dir, "best.ckpt"), model=model, optimizer=opt, scheduler=sched, scaler=scaler, epoch=ep, global_step=global_step, seed=seed, training_config=cfg, dataset_manifest_sha256=man_sha, best_val_metrics=val_row, hardware_env=env)
        save_atomic_checkpoint(os.path.join(out_dir, "last.ckpt"), model=model, optimizer=opt, scheduler=sched, scaler=scaler, epoch=ep, global_step=global_step, seed=seed, training_config=cfg, dataset_manifest_sha256=man_sha, best_val_metrics=val_row, hardware_env=env)
        write_json_atomic(os.path.join(out_dir, "training_history.json"), {"epochs": train_hist})
        write_json_atomic(os.path.join(out_dir, "validation_history.json"), {"epochs": val_hist})
        print(f"  Ep {ep:02d}/{epochs:02d} ({tr_row['duration_s']}s) tr={tr_row['train_loss']:.4f} val_auc={vm['val_macro_image_auroc']:.4f} pix={vm['val_pixel_auroc']} dice={vm['val_dice']} gate={gate_v:.3f}{' *BEST*' if is_best else ''}", flush=True)

    total_s = round(time.perf_counter() - t0, 2)
    write_json_atomic(os.path.join(out_dir, "run_summary.json"), {
        "schema_version": "8.2.0", "run_name": args.run_name, "seed": seed, "n_train": len(tr_ds),
        "n_per_category_banks": n_banks, "epochs": len(train_hist), "best_composite": best_comp,
        "trainable_params": sum(p.numel() for p in all_tp), "total_duration_s": total_s,
        "device": device, "amp_dtype": profile["amp_dtype"], "split_guard": guard.to_dict(),
    })
    build_artifact_manifest(out_dir, extra={"schema_version": "8.2.0", "run_name": args.run_name})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
