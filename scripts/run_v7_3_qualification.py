#!/usr/bin/env python3
"""
VISTA-VLM V7.3 Verified Pretrained DINOv2 & Real-Data Qualification Runner.
==========================================================================
Upgrades V7.2 qualification with:
  1. Authentic verified pretrained DINOv2 ViT-S/14 (`facebook/dinov2-small`,
     pinned revision, SHA-256 verified, NO silent random fallback).
  2. Strict separation of real industrial evaluation (`data/real/`) vs
     isolated synthetic regression (`data/synthetic_fixtures/`).
  3. Complete V7.3 provenance manifest (`evaluation_code_commit`,
     `model_source_commit`, `model_checkpoint_sha256`, `backbone_*`,
     `dataset_manifest_sha256`, `config_sha256`, `calibration_sha256`,
     `git_dirty`, `is_provisional`, `reproduce_command`).
  4. Hardware-aware execution (batch_size=1 + grad_accum_steps for 4GB VRAM / CPU).
  5. Preserves strict V7.2 selective risk-constraint auditing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import vista_vlm
from scripts.acquire_datasets import audit_all_datasets
from vista_vlm.calibration.conformal import ConformalCalibrator
from vista_vlm.calibration.ood import OODDetector
from vista_vlm.calibration.selective import SelectivePredictor
from vista_vlm.data.manifest_manager import resolve_dataset_root
from vista_vlm.data.mvtec import MVTecDataset
from vista_vlm.data.visa import VisADataset
from vista_vlm.evaluation.benchmark_runner import (
    calibrate_baseline_thresholds,
    evaluate_baseline_model,
    evaluate_vista_model,
    tune_vista_pixel_threshold,
)
from vista_vlm.evaluation.metrics import (
    compute_bootstrap_ci,
    compute_statistical_confidence_intervals,
)
from vista_vlm.evaluation.report_generator import evaluate_release_gates
from vista_vlm.models.baselines import PaDiM, PatchCore
from vista_vlm.models.vista_model import VISTAAnomalyModel
from vista_vlm.optimization.benchmark import get_hardware_summary
from vista_vlm.training.trainer import (
    TrainerConfig,
    VISTATrainer,
    save_training_curves,
    set_deterministic_seed,
)
from vista_vlm.utils.logger import setup_logger
from vista_vlm.utils.provenance import (
    build_provenance_metadata,
    compute_file_sha256,
)

logger = setup_logger("vista_vlm.v7_3_qualification")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def _find_visa_root(path: str) -> str:
    """Supports both `data/real/visa/<cat>` and extracted `data/real/visa/VisA_20220922/<cat>`."""
    if os.path.isdir(os.path.join(path, "candle")):
        return path
    nested = os.path.join(path, "VisA_20220922")
    if os.path.isdir(os.path.join(nested, "candle")):
        return nested
    return path


def _load_disjoint_loaders(
    dataset_name: str,
    category: str,
    *,
    root_override: Optional[str] = None,
    image_size: int = 518,
    batch_size: int = 1,
    val_sel_count: int = 4,
    max_train: Optional[int] = None,
    max_test: Optional[int] = None,
    max_cal: Optional[int] = None,
    max_tune: Optional[int] = None,
    allow_synthetic: bool = True,
):
    if root_override is not None:
        root = root_override
        provenance = "real_public_dataset" if "data" + os.sep + "real" in os.path.normpath(root) or "/real/" in root else "custom"
        is_real = provenance == "real_public_dataset"
    else:
        root, provenance, is_real = resolve_dataset_root(dataset_name, allow_synthetic_fallback=allow_synthetic)

    if dataset_name == "visa":
        root = _find_visa_root(root)
        train_full = VisADataset(root, category=category, split="train", image_size=image_size)
        cal_ds = VisADataset(root, category=category, split="val_calibration", image_size=image_size)
        tune_ds = VisADataset(root, category=category, split="val_tuning", image_size=image_size)
        test_ds = VisADataset(root, category=category, split="test", image_size=image_size)
        split_protocol = train_full.split_protocol
    else:
        train_full = MVTecDataset(root, category=category, split="train", image_size=image_size, protocol="4partition")
        cal_ds = MVTecDataset(root, category=category, split="val_calibration", image_size=image_size, protocol="4partition")
        tune_ds = MVTecDataset(root, category=category, split="val_tuning", image_size=image_size, protocol="4partition")
        test_ds = MVTecDataset(root, category=category, split="test", image_size=image_size, protocol="4partition")
        split_protocol = "deterministic_5partition_disjoint_val_selection"

    # Carve disjoint val_selection from tail of train_full
    n_tr_total = len(train_full)
    if max_train is not None and n_tr_total > max_train + val_sel_count:
        tr_indices = list(range(0, max_train))
        sel_indices = list(range(n_tr_total - val_sel_count, n_tr_total))
    elif n_tr_total >= 6:
        n_sel = min(val_sel_count, max(1, n_tr_total // 4))
        tr_indices = list(range(0, n_tr_total - n_sel))
        sel_indices = list(range(n_tr_total - n_sel, n_tr_total))
    else:
        tr_indices = list(range(n_tr_total))
        sel_indices = []

    def _cap_ds(ds, max_n):
        if max_n is None or len(ds) <= max_n:
            return ds
        # Stratified deterministic subset keeping both normal & anomaly proportionally if possible
        idxs = np.linspace(0, len(ds) - 1, num=max_n, dtype=int).tolist()
        return Subset(ds, sorted(set(idxs)))

    train_ds = Subset(train_full, tr_indices)
    sel_ds = Subset(train_full, sel_indices)
    cal_ds = _cap_ds(cal_ds, max_cal)
    tune_ds = _cap_ds(tune_ds, max_tune)
    test_ds = _cap_ds(test_ds, max_test)

    counts = {
        "train": len(train_ds),
        "val_selection": len(sel_ds),
        "val_calibration": len(cal_ds),
        "val_tuning": len(tune_ds),
        "test": len(test_ds),
    }

    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=False),
        DataLoader(sel_ds, batch_size=batch_size, shuffle=False),
        DataLoader(cal_ds, batch_size=batch_size, shuffle=False),
        DataLoader(tune_ds, batch_size=batch_size, shuffle=False),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False),
        provenance,
        is_real,
        split_protocol,
        counts,
    )


def run_qualification(
    *,
    config_path: str = "configs/qualification_v7_3.yaml",
    mode: str = "synthetic_regression",  # "real_visa" | "synthetic_regression" | "auto"
    categories: Optional[List[Dict[str, str]]] = None,
    epochs_override: Optional[int] = None,
    seed_override: Optional[int] = None,
    pretrained: bool = True,
    offline_only: bool = True,
    max_train: Optional[int] = None,
    max_test: Optional[int] = None,
    max_cal: Optional[int] = None,
    max_tune: Optional[int] = None,
    run_baselines: bool = True,
    output_json_name: Optional[str] = None,
    reproduce_cmd: str = "",
) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(seed_override if seed_override is not None else cfg["training"]["seed"])
    epochs = int(epochs_override if epochs_override is not None else cfg["training"]["epochs"])
    set_deterministic_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    hw = get_hardware_summary(device)
    out_dir = cfg.get("output_dir", "reports/v7_3_qualification")
    exp_dir = "experiments/v7_3"
    ckpt_dir = "checkpoints/v7_3"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(exp_dir, "curves"), exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    if categories is None:
        if mode == "real_visa":
            categories = [
                {"dataset": "visa", "name": "candle", "type": "multi_part_assembly"},
                {"dataset": "visa", "name": "capsules", "type": "small_component"},
                {"dataset": "visa", "name": "pcb1", "type": "printed_circuit_board"},
            ]
        else:
            categories = cfg["tracks"]["track_1_in_domain"]["categories"]

    model_label = "VISTA-VLM V7.3 (pretrained)" if pretrained else "VISTA-VLM V7.2-stub (random)"
    model_names = (["PatchCore", "PaDiM", model_label] if run_baselines else [model_label])

    all_img_aurocs: Dict[str, List[float]] = {m: [] for m in model_names}
    all_pix_aurocs: Dict[str, List[float]] = {m: [] for m in model_names}
    all_aupros: Dict[str, List[float]] = {m: [] for m in model_names}
    all_ious: Dict[str, List[float]] = {m: [] for m in model_names}
    all_dices: Dict[str, List[float]] = {m: [] for m in model_names}
    all_fars: Dict[str, List[float]] = {m: [] for m in model_names}

    per_category: Dict[str, Any] = {}
    all_y_true: List[float] = []
    all_y_scores: List[float] = []
    provenances_seen = set()
    protocols_seen = set()
    real_data_available = False
    any_policy_failed = False
    policies_summary: Dict[str, Any] = {}
    backbone_prov: Dict[str, Any] = {}
    first_ckpt_path: Optional[str] = None
    first_cal_path: Optional[str] = None
    epochs_completed_total = 0

    for cat_item in categories:
        dname = cat_item["dataset"]
        cname = cat_item["name"]
        logger.info(f"=== [V7.3 {mode}] {dname}/{cname} | pretrained={pretrained} | epochs={epochs} | seed={seed} ===")

        train_loader, sel_loader, cal_loader, tune_loader, test_loader, prov, is_real, proto, counts = (
            _load_disjoint_loaders(
                dname, cname,
                image_size=cfg["model"]["image_size"],
                batch_size=int(cfg["training"]["batch_size"]),
                max_train=max_train,
                max_test=max_test,
                max_cal=max_cal,
                max_tune=max_tune,
                allow_synthetic=(mode != "real_visa"),
            )
        )
        if mode == "real_visa" and not is_real:
            raise RuntimeError(f"Real VisA dataset required for mode='real_visa', but resolved provenance='{prov}'.")
        if is_real:
            real_data_available = True
        provenances_seen.add(prov)
        protocols_seen.add(proto)

        cat_eval: Dict[str, Any] = {
            "dataset": dname,
            "provenance": prov,
            "is_real": is_real,
            "split_protocol": proto,
            "partition_counts": counts,
        }

        if run_baselines:
            pc = PatchCore(coreset_ratio=0.1, n_neighbors=3, pretrained=pretrained, offline_only=offline_only)
            pc.fit(train_loader, device=device)
            pc_it, pc_pt = calibrate_baseline_thresholds(pc, tune_loader, "patchcore", device=device, category=cname)
            cat_eval["PatchCore"] = evaluate_baseline_model(
                pc, test_loader, "patchcore", device=device, category=cname,
                calibrated_threshold=pc_it, pixel_threshold=pc_pt,
            )

            pad = PaDiM(d_reduced=100, pretrained=pretrained, offline_only=offline_only)
            pad.fit(train_loader, device=device)
            pad_it, pad_pt = calibrate_baseline_thresholds(pad, tune_loader, "padim", device=device, category=cname)
            cat_eval["PaDiM"] = evaluate_baseline_model(
                pad, test_loader, "padim", device=device, category=cname,
                calibrated_threshold=pad_it, pixel_threshold=pad_pt,
            )

        model = VISTAAnomalyModel(
            backbone_name=cfg["model"]["backbone_name"],
            embed_dim=cfg["model"]["embed_dim"],
            out_indices=cfg["model"]["out_indices"],
            proj_dim=cfg["model"]["proj_dim"],
            image_size=cfg["model"]["image_size"],
            fusion_type=cfg["model"]["fusion_type"],
            use_film=bool(cfg["model"]["use_film"]),
            freeze_backbone=bool(cfg["model"]["freeze_backbone"]),
            memory_fusion_weight=float(cfg["model"]["memory_fusion_weight"]),
            coreset_algorithm=cfg["model"]["coreset_algorithm"],
            coreset_max_patches=int(cfg["model"]["coreset_max_patches"]),
            scoring_mode=cfg["model"]["scoring_mode"],
            category=cname,
            pretrained=pretrained,
            backbone_revision=cfg["model"].get("backbone_revision"),
            backbone_local_path=cfg["model"].get("backbone_local_path"),
            backbone_offline_only=offline_only,
            backbone_attn_implementation=cfg["model"].get("backbone_attn_implementation", "sdpa"),
        ).to(device)
        if not backbone_prov:
            backbone_prov = model.get_backbone_provenance()

        tag = "real" if is_real else "synth"
        bb_tag = "pt" if pretrained else "rand"
        ckpt_name = f"vista_{tag}_{dname}_{cname}_{bb_tag}_s{seed}.pth"

        t_cfg = TrainerConfig(
            epochs=epochs,
            batch_size=int(cfg["training"]["batch_size"]),
            grad_accum_steps=int(cfg["training"].get("grad_accum_steps", 1)),
            lr=float(cfg["training"]["lr"]),
            backbone_lr=float(cfg["training"].get("backbone_lr", 1e-5)),
            unfreeze_last_n_blocks=int(cfg["training"].get("unfreeze_last_n_blocks", 0)),
            weight_decay=float(cfg["training"]["weight_decay"]),
            optimizer=cfg["training"]["optimizer"],
            scheduler=cfg["training"]["scheduler"],
            max_grad_norm=float(cfg["training"]["max_grad_norm"]),
            use_amp=bool(cfg["training"]["use_amp"]),
            seed=seed,
            early_stopping_patience=int(cfg["training"]["early_stopping_patience"]),
            early_stopping_min_delta=float(cfg["training"]["early_stopping_min_delta"]),
            selection_metric=cfg["training"]["selection_metric"],
            memory_max_patches=int(cfg["model"]["coreset_max_patches"]),
            image_size=int(cfg["model"]["image_size"]),
            device=device,
            checkpoint_dir=ckpt_dir,
            checkpoint_name=ckpt_name,
            compute_aupro_during_val=False,
        )
        trainer = VISTATrainer(t_cfg)
        train_res = trainer.fit(
            model=model,
            train_loader=train_loader,
            val_loader=sel_loader if len(sel_loader.dataset) > 0 else None,
            fit_memory_first=True,
            category=cname,
            extra_metadata={"dataset": dname, "version": vista_vlm.__version__, "is_real": is_real, "protocol": proto},
        )
        epochs_completed_total = max(epochs_completed_total, train_res.total_epochs_run)
        if first_ckpt_path is None:
            first_ckpt_path = train_res.best_checkpoint_path

        curve_path = os.path.join(exp_dir, "curves", f"{tag}_{dname}_{cname}_{bb_tag}_s{seed}_curves.png")
        save_training_curves(train_res.history, curve_path, title=f"VISTA-VLM V7.3 ({bb_tag}, {tag}) — {dname}/{cname}")

        # Split conformal calibration on val_calibration
        model.eval()
        conformal = ConformalCalibrator(target_false_alarm_rate=float(cfg["calibration"]["target_false_alarm_rate"]))
        cal_scores: List[float] = []
        cal_feats: List[np.ndarray] = []
        with torch.inference_mode():
            for b in cal_loader:
                out = model(b["image"].to(device))
                cal_scores.extend(out["image_score"].cpu().numpy().tolist())
                cal_feats.append(out["global_features"].cpu().numpy())
        tau = conformal.fit(cal_scores, category=cname)
        cal_file = os.path.join(ckpt_dir, f"cal_{tag}_{dname}_{cname}_{bb_tag}_s{seed}.json")
        conformal.save(cal_file)
        if first_cal_path is None:
            first_cal_path = cal_file

        # OOD fitting
        ood = OODDetector(
            metric=cfg["calibration"]["ood_metric"],
            threshold_percentile=float(cfg["calibration"]["ood_threshold_percentile"]),
        )
        ood.fit(np.concatenate(cal_feats, axis=0), category=cname)

        # Selective policy on val_tuning
        tune_scores: List[float] = []
        tune_labels: List[int] = []
        with torch.inference_mode():
            for b in tune_loader:
                out = model(b["image"].to(device))
                tune_scores.extend(out["image_score"].cpu().numpy().tolist())
                tune_labels.extend([int(x) for x in b["label"].cpu().numpy().tolist()])

        sel_strict = SelectivePredictor(confidence_level=float(cfg["calibration"]["selective_confidence_level"]))
        strict_pol = sel_strict.optimize_operating_point(
            scores=tune_scores, labels=tune_labels, calibrated_threshold=tau,
            target_risk=float(cfg["calibration"]["selective_target_risk"]),
            min_coverage=float(cfg["calibration"]["selective_min_coverage"]),
            enforce_upper_bound=True, category=cname, provenance=prov,
        )

        sel_pred = SelectivePredictor(confidence_level=float(cfg["calibration"]["selective_confidence_level"]))
        pol = sel_pred.optimize_operating_point(
            scores=tune_scores, labels=tune_labels, calibrated_threshold=tau,
            target_risk=float(cfg["calibration"]["selective_target_risk"]),
            min_coverage=float(cfg["calibration"]["selective_min_coverage"]),
            enforce_upper_bound=bool(cfg["calibration"].get("selective_enforce_upper_bound", False)),
            category=cname, provenance=prov,
        )
        if pol["selected_delta"] is None:
            any_policy_failed = True
        sel_pred.save_policy(os.path.join(ckpt_dir, f"policy_{tag}_{dname}_{cname}_{bb_tag}_s{seed}.json"), policy=pol)

        # Pixel threshold tuned strictly on val_tuning
        pix_t = tune_vista_pixel_threshold(model, tune_loader, device=device)

        # Final untouched test evaluation
        res = evaluate_vista_model(model, test_loader, device=device, calibrated_threshold=tau, pixel_threshold=pix_t)
        yt = res["raw_scores"]["y_true"]
        ys = res["raw_scores"]["y_scores"]

        fp_eval = sel_pred.evaluate_false_pass_risk(
            scores=ys, labels=yt, calibrated_threshold=tau,
            uncertainty_band=pol["selected_delta"], provenance=prov,
            target_risk=float(cfg["calibration"]["selective_target_risk"]),
        )
        res["selective_prediction"] = fp_eval
        res["selective_policy"] = pol
        res["selective_strict_upper_bound_policy"] = strict_pol
        res["training_summary"] = {
            "best_epoch": train_res.best_epoch,
            "total_epochs_run": train_res.total_epochs_run,
            "early_stopped": train_res.early_stopped,
            "best_selection_metric": train_res.best_selection_metric,
            "best_checkpoint_sha256": train_res.best_checkpoint_sha256,
            "total_duration_s": train_res.total_duration_s,
            "peak_gpu_memory_mb": train_res.peak_gpu_memory_mb,
            "diagnostics": train_res.diagnostics,
        }
        cat_eval[model_label] = res
        per_category[f"{dname}/{cname}"] = cat_eval

        policies_summary[f"{dname}/{cname}"] = {
            "empirical_policy_status": pol["status"],
            "strict_upper_bound_status": strict_pol["status"],
            "selected_delta": pol["selected_delta"],
            "test_coverage": fp_eval["coverage"],
            "test_false_passes": fp_eval["false_passes"],
            "test_defective_accepted": fp_eval["defective_accepted"],
            "test_false_pass_rate": fp_eval["observed_false_pass_rate"],
            "test_exact_upper_bound_95": fp_eval["false_pass_exact_upper_bound_95"],
            "guarantee_status": fp_eval["guarantee_status"],
        }
        all_y_true.extend(yt)
        all_y_scores.extend(ys)

        for mn in model_names:
            rm = cat_eval[mn]
            all_img_aurocs[mn].append(rm["image_level"]["auroc"])
            all_pix_aurocs[mn].append(rm["pixel_level"]["pixel_auroc"])
            all_aupros[mn].append(rm["pixel_level"]["aupro"])
            all_ious[mn].append(rm["pixel_level"]["iou"])
            all_dices[mn].append(rm["pixel_level"]["dice"])
            all_fars[mn].append(rm["reliability"]["empirical_false_alarm_rate"])

    macro_metrics: Dict[str, Any] = {}
    for mn in model_names:
        macro_metrics[mn] = {
            "image_auroc": compute_statistical_confidence_intervals(all_img_aurocs[mn]),
            "pixel_auroc": compute_statistical_confidence_intervals(all_pix_aurocs[mn]),
            "aupro": compute_statistical_confidence_intervals(all_aupros[mn]),
            "iou": compute_statistical_confidence_intervals(all_ious[mn]),
            "dice": compute_statistical_confidence_intervals(all_dices[mn]),
            "false_alarm_rate": compute_statistical_confidence_intervals(all_fars[mn]),
        }

    boot_ci = compute_bootstrap_ci(np.array(all_y_true), np.array(all_y_scores), n_bootstraps=1000, confidence=0.95)

    # Locate dataset manifest hash if present
    manifest_candidates = [
        "data/manifests/real/visa_acquisition_manifest.json" if real_data_available else "data/manifests/synthetic/mvtec_manifest.json"
    ]
    manifest_path = next((p for p in manifest_candidates if os.path.isfile(p)), None)
    manifest_hash = compute_file_sha256(manifest_path) if manifest_path else "unavailable"

    # Load latency profile if available
    lat_p95_ms = None
    lat_path = "experiments/v7_3/inference_profile.json"
    if os.path.isfile(lat_path):
        with open(lat_path, "r", encoding="utf-8") as f:
            lat_p95_ms = json.load(f).get("summary", {}).get("sdpa_p95_ms")

    ds_audit = audit_all_datasets()
    gate_b_pass = bool(ds_audit["gate_b_status"] == "PASSED" and real_data_available)

    gates = evaluate_release_gates(
        macro_metrics=macro_metrics[model_label],
        gate_a_pass=True,
        gate_b_pass=gate_b_pass,
        selective_audit_pass=False,
        selective_audit_evidence=(
            f"Real-data available={real_data_available}; any_policy_infeasible={any_policy_failed}. "
            "Exact Clopper-Pearson upper-bound certification (<1% FP at 95% confidence) requires N_def_accepted >= 299 zero failures on an independent audit set."
        ),
        latency_p95_ms=lat_p95_ms,
        latency_device=hw.get("cuda_device_name") or hw.get("device", "cpu"),
        pilot_complete=False,
        real_data_available=real_data_available,
    )
    if ds_audit["gate_b_status"] == "PARTIAL":
        gates["Gate_B_Real_Dataset_Validation"] = {
            "status": "PARTIAL",
            "evidence": ds_audit["reason"],
        }

    metadata = build_provenance_metadata(
        experiment_prefix=f"v7_3_{mode}_{'pt' if pretrained else 'rand'}",
        model_checkpoint_path=first_ckpt_path,
        backbone_info=backbone_prov,
        dataset_provenance=",".join(sorted(provenances_seen)),
        dataset_manifest_path=manifest_path,
        dataset_manifest_sha256=manifest_hash,
        config_path=config_path,
        calibration_path=first_cal_path,
        seed=seed,
        epochs_budget=epochs,
        epochs_completed=epochs_completed_total,
        device=device,
        hardware_summary=f"{hw.get('processor')} ({hw.get('cpu_count')} threads, CUDA={hw.get('cuda_available')})",
        reproduce_command=reproduce_cmd or " ".join(sys.argv),
        allow_dirty=True,
        extra={
            "is_real": real_data_available,
            "mode": mode,
            "split_protocol": ",".join(sorted(protocols_seen)),
            "sample_count": len(all_y_true),
        },
    )

    report = {
        "metadata": metadata,
        "dataset_audit_status": ds_audit["gate_b_status"],
        "gates": gates,
        "tracks": {
            "track_1_in_domain": {
                "per_category": per_category,
                "macro_metrics": macro_metrics,
            }
        },
        "bootstrap_cis": {model_label: boot_ci},
        "selective_policies_summary": policies_summary,
    }

    fname = output_json_name or f"v7_3_{mode}_{'pt' if pretrained else 'rand'}_s{seed}.json"
    out_json = os.path.join(out_dir, fname)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=_json_default)
    logger.info(f"Saved V7.3 report to {out_json}")
    return report


def main():
    parser = argparse.ArgumentParser(description="VISTA-VLM V7.3 Qualification Runner")
    parser.add_argument("--config", default="configs/qualification_v7_3.yaml")
    parser.add_argument("--mode", choices=["synthetic_regression", "real_visa"], default="synthetic_regression")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--random-stub", action="store_true", help="Explicitly run legacy random stub for ablation comparison ONLY")
    parser.add_argument("--online", action="store_true", help="Allow HF Hub download if cache missing")
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-test", type=int, default=None)
    parser.add_argument("--max-cal", type=int, default=None)
    parser.add_argument("--max-tune", type=int, default=None)
    parser.add_argument("--no-baselines", action="store_true")
    parser.add_argument("--categories", default=None, help="Comma-separated category names to evaluate")
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    cats_override = None
    if args.categories:
        dset_default = "visa" if args.mode == "real_visa" else "mvtec"
        cats_override = [
            {"dataset": dset_default, "name": c.strip(), "type": "selected"}
            for c in args.categories.split(",") if c.strip()
        ]

    run_qualification(
        config_path=args.config,
        mode=args.mode,
        categories=cats_override,
        epochs_override=args.epochs,
        seed_override=args.seed,
        pretrained=(not args.random_stub),
        offline_only=(not args.online),
        max_train=args.max_train,
        max_test=args.max_test,
        max_cal=args.max_cal,
        max_tune=args.max_tune,
        run_baselines=(not args.no_baselines),
        output_json_name=args.output_json,
        reproduce_cmd="python " + " ".join(sys.argv),
    )


if __name__ == "__main__":
    main()
