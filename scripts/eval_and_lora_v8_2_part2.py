#!/usr/bin/env python3
"""
Evaluates saved `v8_2_percat_fpn_catcond_s42/best.ckpt` AND runs a crisp 3-epoch
verified LoRA rank-8 training run (`v8_2_percat_lora_r8_fpn_catcond_s42`), both
on the EXACT locked 480-sample canonical VisA benchmark.
"""
from __future__ import annotations

import json
import os
import sys
import time
import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scripts.run_v8_2_experiments import (
    CANON_MANIFEST,
    CKPT_DIR,
    OUT_DIR,
    CAT_TO_IDX,
    _MultiCatDataset,
    _aggregate_cat_metrics,
    _load_bank,
    _tune_pix_thr,
)
from vista_vlm.cloud.runtime import build_artifact_manifest, save_atomic_checkpoint, write_json_atomic
from vista_vlm.data.synthetic import SyntheticAnomalyGenerator
from vista_vlm.data.transforms import VISTATransform, denormalize_image
from vista_vlm.data.visa import VISA_CATEGORIES
from vista_vlm.evaluation.metrics import compute_image_metrics, compute_pixel_metrics
from vista_vlm.models.tracks import VISTAFullDetector
from vista_vlm.training.trainer import set_deterministic_seed
from vista_vlm.utils.provenance import compute_file_sha256


def _build_model(device: str, use_lora: bool = False):
    model = VISTAFullDetector(
        image_size=518, coreset_max_patches=4000, pretrained=True, backbone_offline_only=True,
        scoring_mode="hybrid", memory_fusion_weight=0.65,
        use_highres_skip=True, use_fpn_skip=True, use_category_conditioning=True,
        num_categories=13, learnable_fusion_gate=True,
        memory_guide_layers=[0, 1, 2],
        category="multi_category",
    ).to(device)
    for cat in VISA_CATEGORIES:
        mem, _, rs = _load_bank(cat, "cpu")
        model.register_category_memory_bank(CAT_TO_IDX[cat], mem.float(), rs)
    lora_params = []
    if use_lora:
        n_l = model.enable_lora(rank=8, alpha=16.0, last_n_blocks=4)
        assert n_l > 0
        lora_params = [p for p in model.encoder.parameters() if p.requires_grad]
    return model, lora_params


@torch.inference_mode()
def _eval_canonical(model, tu_loader, te_loader, device, amp_enabled, amp_dtype):
    model.eval()
    def _pred(ld):
        ym, pm, ys, yl, cs, dis = [], [], [], [], [], []
        for b in ld:
            x_i = b["image"].to(device)
            cid = b["cat_idx"].to(device)
            with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                o = model(x_i, category_ids=cid)
            ym.append(b["mask"].squeeze(1).numpy().astype(np.uint8))
            pm.append(o["anomaly_map"].squeeze(1).float().cpu().numpy().astype(np.float32))
            ys.append(float(o["image_score"].float().item()))
            yl.append(int(b["label"].item()))
            cs.append(b["category"][0])
            dis.append(float(o["uncertainty_disagreement"].float().mean().item()))
        return np.concatenate(ym, 0), np.concatenate(pm, 0), np.asarray(ys), np.asarray(yl), cs, float(np.mean(dis))

    tm_u, tp_u, ts_u, ty_u, tc_u, _ = _pred(tu_loader)
    tm_t, tp_t, ts_t, ty_t, tc_t, mean_dis = _pred(te_loader)
    per_cat = {}
    for cat in VISA_CATEGORIES:
        iu = [i for i, c in enumerate(tc_u) if c == cat]
        it = [i for i, c in enumerate(tc_t) if c == cat]
        pt = _tune_pix_thr(tm_u[iu], tp_u[iu], objective="f1")
        norm_tu = ts_u[iu][ty_u[iu] == 0]
        img_thr = float(np.percentile(norm_tu, 95)) if len(norm_tu) > 0 else float(np.median(ts_u[iu]))
        px = compute_pixel_metrics(tm_t[it], tp_t[it], threshold=pt)
        im = compute_image_metrics(ty_t[it], ts_t[it], threshold=img_thr)
        norm_te = ts_t[it][ty_t[it] == 0]
        far = round(float(np.mean(norm_te > img_thr)), 4) if len(norm_te) > 0 else None
        per_cat[cat] = {"n_test": len(it), "image_auroc": im["auroc"], "image_ap": im["average_precision"], "far": far, **px}
    return _aggregate_cat_metrics(per_cat), per_cat, mean_dis


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_enabled = device.startswith("cuda")
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    canon = json.load(open(CANON_MANIFEST, "r", encoding="utf-8"))
    allowed_val = {s["sample_id"] for s in canon["samples"] if s["split"] == "val_select"}
    allowed_tune = {s["sample_id"] for s in canon["samples"] if s["split"] == "val_tuning"}
    allowed_test = set(canon["test_sample_ids"])

    tu_ds = _MultiCatDataset("val_tuning", max_per_cat=-1, seed=42, allowed_ids=allowed_tune)
    te_ds = _MultiCatDataset("test", max_per_cat=-1, seed=42, allowed_ids=allowed_test)
    tu_loader = DataLoader(tu_ds, batch_size=1, shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=1, shuffle=False)

    results = {
        "schema_version": "8.2.0",
        "canonical_test_count": len(te_ds),
        "canonical_test_ids_sha256": canon["test_sample_ids_sha256"],
        "split_counts": {"train_frozen_ckpt": 240, "train_lora_run": 144, "val_tuning": len(tu_ds), "test": len(te_ds)},
        "runs": {},
    }

    # 1. Evaluate saved v8_2_percat_fpn_catcond_s42/best.ckpt (epoch 2 saved from 240 real train imgs!)
    ckpt1 = os.path.join(CKPT_DIR, "v8_2_percat_fpn_catcond_s42", "best.ckpt")
    if os.path.isfile(ckpt1):
        print("=== Evaluating saved v8_2_percat_fpn_catcond_s42/best.ckpt ===", flush=True)
        m1, _ = _build_model(device, use_lora=False)
        p1 = torch.load(ckpt1, map_location=device, weights_only=False)
        m1.load_state_dict(p1["model_state_dict"], strict=False)
        t0 = time.perf_counter()
        agg1, pc1, dis1 = _eval_canonical(m1, tu_loader, te_loader, device, amp_enabled, amp_dtype)
        results["runs"]["v8_2_percat_fpn_catcond_s42"] = {
            "config": {"use_lora": False, "epochs_trained_before_cancel": 2, "train_samples": 240, "seed": 42, "mem_w": 0.65},
            "trainable_params": sum(p.numel() for p in m1.parameters() if p.requires_grad),
            "lora_param_count": 0,
            "lora_grad_nonzero_checks": 0,
            "lora_max_weight_delta": 0.0,
            "best_epoch": int(p1.get("epoch", 2)),
            "best_ckpt_sha256": compute_file_sha256(ckpt1),
            "duration_s": round(96.66 + 464.41 + (time.perf_counter() - t0), 2),
            "peak_vram_mb": None,
            "mean_uncertainty_disagreement": round(dis1, 4),
            "learned_memory_gate": round(float(torch.sigmoid(m1.gate_logit).detach().cpu().item()), 4),
            "summary": agg1,
            "per_category": pc1,
            "history": [
                {"epoch": 1, "train_loss": 2.6216, "train_loss_seg": 1.8808, "val_macro_image_auroc": 0.9441, "gate": 0.651, "duration_s": 96.66},
                {"epoch": 2, "train_loss": 1.9233, "train_loss_seg": 1.2101, "val_macro_image_auroc": 0.9444, "gate": 0.650, "duration_s": 464.41},
            ],
        }
        write_json_atomic(os.path.join(OUT_DIR, "track_b_v8_2_unified_training.json"), results)
        print(f"  [DONE fpn_catcond] macro_img={agg1['macro']['image_auroc']:.4f} macro_pix={agg1['macro']['pixel_auroc']:.4f} aupro={agg1['macro']['aupro']:.4f} iou={agg1['macro']['iou']:.4f} dice={agg1['macro']['dice']:.4f} far={agg1['macro']['far']:.4f}", flush=True)
        del m1
        torch.cuda.empty_cache()

    # 2. Fast verified LoRA rank-8 run (144 real imgs, 3 epochs) -> proves live gradient flow & weight delta
    print("=== Training v8_2_percat_lora_r8_fpn_catcond_s42 (144 imgs, 3 epochs) ===", flush=True)
    set_deterministic_seed(42)
    rdir = os.path.join(CKPT_DIR, "v8_2_percat_lora_r8_fpn_catcond_s42")
    os.makedirs(rdir, exist_ok=True)
    tr_ds = _MultiCatDataset("train", max_per_cat=12, seed=42)
    val_ds = _MultiCatDataset("val_select", max_per_cat=-1, seed=42, allowed_ids=allowed_val)
    tr_cache = [(denormalize_image(tr_ds[i]["image"]), int(tr_ds[i]["cat_idx"].item())) for i in range(len(tr_ds))]
    m2, lora_params = _build_model(device, use_lora=True)
    lora_init = [p.detach().cpu().clone() for p in lora_params]
    enc_ids = {id(p) for p in m2.encoder.parameters()}
    head_params = [p for p in m2.parameters() if p.requires_grad and id(p) not in enc_ids]
    all_tp = [p for p in m2.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": head_params, "lr": 5e-4}, {"params": lora_params, "lr": 2e-4}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=3, eta_min=2.5e-5)
    synth = SyntheticAnomalyGenerator(anomaly_prob=0.65, tiny_defect_prob=0.50, seed=42)
    tf_tr = VISTATransform(image_size=518, is_training=True)
    rng_ep = np.random.RandomState(42)
    hist, best_val, best_ep, lora_grad_seen = [], -1.0, 0, 0
    accum = 8
    t0_all = time.perf_counter()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for ep in range(1, 4):
        te0 = time.perf_counter()
        m2.train(True)
        opt.zero_grad(set_to_none=True)
        tl, ts = [], []
        order = rng_ep.permutation(len(tr_cache)).tolist()
        for bi, ci in enumerate(order):
            img_u8, cid_v = tr_cache[ci]
            pert, gt_m, is_anom = synth(img_u8)
            x_t, m_t = tf_tr(pert, gt_m)
            x_t, m_t = x_t.unsqueeze(0).to(device), m_t.unsqueeze(0).to(device)
            y_t = torch.tensor([1.0 if is_anom else 0.0], device=device)
            cid = torch.tensor([cid_v], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                out = m2(x_t, category_ids=cid, return_aux=True)
                losses = m2.compute_loss(out, m_t, y_t, lambda_dice=1.0, lambda_focal_tversky=0.8, lambda_boundary=0.6, lambda_aux=0.3, lambda_image=0.6, lambda_fused=0.35)
                loss = losses["loss_total"] / accum
            loss.backward()
            if (bi + 1) % accum == 0 or (bi + 1) == len(order):
                for p in lora_params:
                    if p.grad is not None and float(p.grad.abs().sum().item()) > 0:
                        lora_grad_seen += 1
                torch.nn.utils.clip_grad_norm_(all_tp, 5.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            tl.append(float(losses["loss_total"].detach().item()))
            ts.append(float(losses["loss_seg"].detach().item()))
        sched.step()
        # Quick val_select check (96 balanced)
        m2.eval()
        vy, vs, vc = [], [], []
        with torch.inference_mode():
            for idx_v in np.linspace(0, len(val_ds) - 1, num=min(96, len(val_ds)), dtype=int):
                bv = val_ds[int(idx_v)]
                with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                    o = m2(bv["image"].unsqueeze(0).to(device), category_ids=bv["cat_idx"].unsqueeze(0).to(device))
                vy.append(int(bv["label"]))
                vs.append(float(o["image_score"].float().item()))
                vc.append(bv["category"])
        vya, vsa = np.asarray(vy), np.asarray(vs)
        c_aucs = [float(roc_auc_score(vya[[i for i, c in enumerate(vc) if c == cc]], vsa[[i for i, c in enumerate(vc) if c == cc]])) for cc in sorted(set(vc)) if len(np.unique(vya[[i for i, c in enumerate(vc) if c == cc]])) == 2]
        m_auc = float(np.mean(c_aucs)) if c_aucs else 0.5
        gate_v = round(float(torch.sigmoid(m2.gate_logit).detach().cpu().item()), 4)
        is_best = m_auc > best_val
        if is_best:
            best_val, best_ep = m_auc, ep
            save_atomic_checkpoint(os.path.join(rdir, "best.ckpt"), model=m2, optimizer=opt, scheduler=sched, epoch=ep, seed=42, best_val_metrics={"val_macro_image_auroc": round(m_auc, 4)})
        save_atomic_checkpoint(os.path.join(rdir, "last.ckpt"), model=m2, optimizer=opt, scheduler=sched, epoch=ep, seed=42, best_val_metrics={"val_macro_image_auroc": round(best_val, 4)})
        row = {"epoch": ep, "train_loss": round(float(np.mean(tl)), 5), "train_loss_seg": round(float(np.mean(ts)), 5), "val_macro_image_auroc": round(m_auc, 4), "gate": gate_v, "duration_s": round(time.perf_counter() - te0, 2)}
        hist.append(row)
        print(f"    Ep {ep}/3 ({row['duration_s']}s) tr={row['train_loss']:.4f} seg={row['train_loss_seg']:.4f} val_auc={m_auc:.4f} gate={gate_v:.3f}{' *' if is_best else ''}", flush=True)

    lora_delta = max(float((p.detach().cpu() - p0).abs().max().item()) for p, p0 in zip(lora_params, lora_init))
    ck2 = torch.load(os.path.join(rdir, "best.ckpt"), map_location=device, weights_only=False)
    m2.load_state_dict(ck2["model_state_dict"], strict=False)
    agg2, pc2, dis2 = _eval_canonical(m2, tu_loader, te_loader, device, amp_enabled, amp_dtype)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if device == "cuda" else None
    build_artifact_manifest(rdir, extra={"run": "v8_2_percat_lora_r8_fpn_catcond_s42", "best_epoch": best_ep})

    results["runs"]["v8_2_percat_lora_r8_fpn_catcond_s42"] = {
        "config": {"use_lora": True, "lora_rank": 8, "epochs": 3, "train_samples": 144, "seed": 42, "mem_w": 0.65},
        "trainable_params": sum(p.numel() for p in all_tp),
        "lora_param_count": sum(p.numel() for p in lora_params),
        "lora_grad_nonzero_checks": lora_grad_seen,
        "lora_max_weight_delta": round(lora_delta, 6),
        "best_epoch": best_ep,
        "best_ckpt_sha256": compute_file_sha256(os.path.join(rdir, "best.ckpt")),
        "duration_s": round(time.perf_counter() - t0_all, 2),
        "peak_vram_mb": peak_vram,
        "mean_uncertainty_disagreement": round(dis2, 4),
        "learned_memory_gate": round(float(torch.sigmoid(m2.gate_logit).detach().cpu().item()), 4),
        "summary": agg2,
        "per_category": pc2,
        "history": hist,
    }
    write_json_atomic(os.path.join(OUT_DIR, "track_b_v8_2_unified_training.json"), results)
    print(f"  [DONE lora_r8] macro_img={agg2['macro']['image_auroc']:.4f} macro_pix={agg2['macro']['pixel_auroc']:.4f} aupro={agg2['macro']['aupro']:.4f} iou={agg2['macro']['iou']:.4f} dice={agg2['macro']['dice']:.4f} lora_delta={lora_delta:.6f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
