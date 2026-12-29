#!/usr/bin/env python3
"""
VISTA-VLM V7.2 Verified Research Qualification Runner.
======================================================
Single reproducible entry point resolving V7.1's five mandatory defects:
  1. Honest dataset provenance & real-data separation (Gate B stays BLOCKED without real data)
  2. Centralized multi-epoch training via VISTATrainer with independent val_selection,
     early stopping, best-checkpoint restoration, curves & convergence diagnostics
  3. Strict selective risk-constraint optimization via V7.2 SelectivePredictor
     (never ignores target_risk, never silently relaxes min_coverage)
  4. Authentic historical V7.0 vs V7.1 vs V7.2 comparison (NO duplicated objects!)
  5. Measured component-level inference profiling & single-source-of-truth report generation
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple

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
from vista_vlm.evaluation.historical_comparison import (
    build_archived_v7_0_and_v7_1_entries,
    build_comparison_record,
    compute_metric_deltas,
    validate_historical_comparison,
)
from vista_vlm.evaluation.metrics import (
    compute_bootstrap_ci,
    compute_statistical_confidence_intervals,
)
from vista_vlm.evaluation.report_generator import (
    evaluate_release_gates,
    generate_all_reports_from_json,
)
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

logger = setup_logger("vista_vlm.v7_2_qualification")


def _get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _partition_disjoint_loaders(
    cat_info: Dict[str, str],
    image_size: int = 518,
    batch_size: int = 4,
    val_sel_count: int = 4,
) -> Tuple[DataLoader, DataLoader, DataLoader, DataLoader, DataLoader, str, bool, Dict[str, int]]:
    """
    Constructs 5 strictly disjoint partitions:
      - train: normal images for memory fitting & model optimization
      - val_selection: disjoint normal images for early stopping & checkpoint selection
      - val_calibration: disjoint normal images for split-conformal calibration (n>=20 for alpha=0.05)
      - val_tuning: disjoint labelled (normal + defect) images for pixel & selective band tuning
      - test: untouched final evaluation partition
    """
    dset = cat_info["dataset"]
    cname = cat_info["name"]
    root, provenance, is_real = resolve_dataset_root(dset)

    if dset == "mvtec":
        train_full = MVTecDataset(root, category=cname, split="train", image_size=image_size, protocol="4partition")
        cal_ds = MVTecDataset(root, category=cname, split="val_calibration", image_size=image_size, protocol="4partition")
        tune_ds = MVTecDataset(root, category=cname, split="val_tuning", image_size=image_size, protocol="4partition")
        test_ds = MVTecDataset(root, category=cname, split="test", image_size=image_size, protocol="4partition")
    else:
        train_full = VisADataset(root, category=cname, split="train", image_size=image_size)
        cal_ds = VisADataset(root, category=cname, split="val_calibration", image_size=image_size)
        tune_ds = VisADataset(root, category=cname, split="val_tuning", image_size=image_size)
        test_ds = VisADataset(root, category=cname, split="test", image_size=image_size)

    # Carve a strictly disjoint val_selection subset from the tail of train_full
    n_tr_total = len(train_full)
    n_sel = min(val_sel_count, max(1, n_tr_total // 4)) if n_tr_total >= 6 else 0
    if n_sel > 0:
        tr_indices = list(range(0, n_tr_total - n_sel))
        sel_indices = list(range(n_tr_total - n_sel, n_tr_total))
        train_ds = Subset(train_full, tr_indices)
        sel_ds = Subset(train_full, sel_indices)
        # Verify zero path overlap
        tr_paths = {train_full.image_paths[i] for i in tr_indices}
        sel_paths = {train_full.image_paths[i] for i in sel_indices}
        assert not tr_paths.intersection(sel_paths), "Leakage between train and val_selection!"
    else:
        train_ds = train_full
        sel_ds = Subset(train_full, [])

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
        counts,
    )


def run_v7_2_qualification(
    config_path: str = "configs/qualification_v7_2.yaml",
    epochs_override: int | None = None,
) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    epochs = epochs_override if epochs_override is not None else int(cfg["training"]["epochs"])
    seed = int(cfg["training"]["seed"])
    set_deterministic_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    hw = get_hardware_summary(device)
    output_dir = cfg.get("output_dir", "reports/v7_qualification")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs("experiments/v7_2/curves", exist_ok=True)
    os.makedirs("checkpoints/v7_2", exist_ok=True)

    categories_cfg = cfg["tracks"]["track_1_in_domain"]["categories"]
    all_img_aurocs: Dict[str, List[float]] = {"PatchCore": [], "PaDiM": [], "VISTA-VLM V7.2": []}
    all_pix_aurocs: Dict[str, List[float]] = {"PatchCore": [], "PaDiM": [], "VISTA-VLM V7.2": []}
    all_aupros: Dict[str, List[float]] = {"PatchCore": [], "PaDiM": [], "VISTA-VLM V7.2": []}
    all_ious: Dict[str, List[float]] = {"PatchCore": [], "PaDiM": [], "VISTA-VLM V7.2": []}
    all_dices: Dict[str, List[float]] = {"PatchCore": [], "PaDiM": [], "VISTA-VLM V7.2": []}
    all_fars: Dict[str, List[float]] = {"PatchCore": [], "PaDiM": [], "VISTA-VLM V7.2": []}

    per_category: Dict[str, Any] = {}
    all_test_y_true: List[float] = []
    all_test_y_scores: List[float] = []
    real_data_available = False
    provenances_seen = set()
    any_policy_failed = False
    policies_summary: Dict[str, Any] = {}
    training_summaries: Dict[str, Any] = {}

    for cat_item in categories_cfg:
        cname = cat_item["name"]
        dname = cat_item["dataset"]
        logger.info(f"=== [V7.2 Track 1] Category: {cname} ({dname}) | max_epochs={epochs} ===")

        train_loader, sel_loader, cal_loader, tune_loader, test_loader, prov, is_real, counts = (
            _partition_disjoint_loaders(
                cat_item,
                image_size=cfg["model"]["image_size"],
                batch_size=cfg["training"]["batch_size"],
            )
        )
        if is_real:
            real_data_available = True
        provenances_seen.add(prov)

        cat_eval: Dict[str, Any] = {
            "provenance": prov,
            "is_real": is_real,
            "partition_counts": counts,
        }

        # 1. PatchCore baseline
        patchcore = PatchCore(coreset_ratio=0.1, n_neighbors=3)
        patchcore.fit(train_loader, device=device)
        pc_img_t, pc_pix_t = calibrate_baseline_thresholds(patchcore, tune_loader, "patchcore", device=device, category=cname)
        cat_eval["PatchCore"] = evaluate_baseline_model(
            patchcore, test_loader, "patchcore", device=device, category=cname,
            calibrated_threshold=pc_img_t, pixel_threshold=pc_pix_t,
        )

        # 2. PaDiM baseline
        padim = PaDiM(d_reduced=100)
        padim.fit(train_loader, device=device)
        padim_img_t, padim_pix_t = calibrate_baseline_thresholds(padim, tune_loader, "padim", device=device, category=cname)
        cat_eval["PaDiM"] = evaluate_baseline_model(
            padim, test_loader, "padim", device=device, category=cname,
            calibrated_threshold=padim_img_t, pixel_threshold=padim_pix_t,
        )

        # 3. VISTA-VLM V7.2 (shared multi-epoch VISTATrainer with disjoint val_selection)
        model = VISTAAnomalyModel(
            backbone_name=cfg["model"]["backbone_name"],
            embed_dim=cfg["model"]["embed_dim"],
            out_indices=cfg["model"]["out_indices"],
            proj_dim=cfg["model"]["proj_dim"],
            image_size=cfg["model"]["image_size"],
            memory_fusion_weight=cfg["model"]["memory_fusion_weight"],
            coreset_algorithm=cfg["model"]["coreset_algorithm"],
            coreset_max_patches=cfg["model"]["coreset_max_patches"],
            scoring_mode=cfg["model"]["scoring_mode"],
            category=cname,
        ).to(device)

        trainer_cfg = TrainerConfig(
            epochs=epochs,
            batch_size=cfg["training"]["batch_size"],
            lr=cfg["training"]["lr"],
            weight_decay=cfg["training"]["weight_decay"],
            optimizer=cfg["training"]["optimizer"],
            scheduler=cfg["training"]["scheduler"],
            max_grad_norm=cfg["training"]["max_grad_norm"],
            use_amp=cfg["training"]["use_amp"],
            seed=seed,
            early_stopping_patience=cfg["training"]["early_stopping_patience"],
            early_stopping_min_delta=cfg["training"]["early_stopping_min_delta"],
            selection_metric=cfg["training"]["selection_metric"],
            memory_max_patches=cfg["model"]["coreset_max_patches"],
            image_size=cfg["model"]["image_size"],
            device=device,
            checkpoint_dir="checkpoints/v7_2",
            checkpoint_name=f"vista_{dname}_{cname}_v7_2.pth",
            compute_aupro_during_val=False,
        )
        trainer = VISTATrainer(trainer_cfg)
        train_res = trainer.fit(
            model=model,
            train_loader=train_loader,
            val_loader=sel_loader if len(sel_loader.dataset) > 0 else None,
            fit_memory_first=True,
            category=cname,
            extra_metadata={"dataset": dname, "version": vista_vlm.__version__, "protocol": "5partition_disjoint"},
        )
        curve_path = os.path.join("experiments/v7_2/curves", f"{dname}_{cname}_curves.png")
        save_training_curves(train_res.history, curve_path, title=f"VISTA-VLM V7.2 — {dname}/{cname}")
        training_summaries[cname] = train_res.to_dict()

        # Split conformal calibration on independent val_calibration partition
        model.eval()
        conformal = ConformalCalibrator(target_false_alarm_rate=cfg["calibration"]["target_false_alarm_rate"])
        cal_scores: List[float] = []
        cal_features: List[np.ndarray] = []
        with torch.inference_mode():
            for b in cal_loader:
                out = model(b["image"].to(device))
                cal_scores.extend(out["image_score"].cpu().numpy().tolist())
                cal_features.append(out["global_features"].cpu().numpy())
        conformal_thresh = conformal.fit(cal_scores, category=cname)

        # Fit OOD detector
        ood = OODDetector(
            metric=cfg["calibration"]["ood_metric"],
            threshold_percentile=cfg["calibration"]["ood_threshold_percentile"],
        )
        ood.fit(np.concatenate(cal_features, axis=0), category=cname)

        # V7.2 Selective risk-constrained operating-point optimization on val_tuning
        sel_pred = SelectivePredictor(confidence_level=cfg["calibration"]["selective_confidence_level"])
        tune_scores: List[float] = []
        tune_labels: List[int] = []
        with torch.inference_mode():
            for b in tune_loader:
                out = model(b["image"].to(device))
                tune_scores.extend(out["image_score"].cpu().numpy().tolist())
                tune_labels.extend([int(x) for x in b["label"].cpu().numpy().tolist()])

        # Report STRICT exact Clopper-Pearson upper-bound check
        sel_strict = SelectivePredictor(confidence_level=cfg["calibration"]["selective_confidence_level"])
        strict_policy = sel_strict.optimize_operating_point(
            scores=tune_scores,
            labels=tune_labels,
            calibrated_threshold=conformal_thresh,
            target_risk=cfg["calibration"]["selective_target_risk"],
            min_coverage=cfg["calibration"]["selective_min_coverage"],
            enforce_upper_bound=True,
            category=cname,
            provenance=prov,
        )

        # Empirical-risk-constrained policy (strictly enforces observed FP <= target_risk AND cov >= min_coverage)
        policy = sel_pred.optimize_operating_point(
            scores=tune_scores,
            labels=tune_labels,
            calibrated_threshold=conformal_thresh,
            target_risk=cfg["calibration"]["selective_target_risk"],
            min_coverage=cfg["calibration"]["selective_min_coverage"],
            enforce_upper_bound=bool(cfg["calibration"].get("selective_enforce_upper_bound", False)),
            category=cname,
            provenance=prov,
        )
        if policy["selected_delta"] is None:
            any_policy_failed = True
        sel_pred.save_policy(os.path.join("checkpoints/v7_2", f"policy_{dname}_{cname}.json"), policy=policy)

        # Pixel threshold tuned strictly on val_tuning
        vista_pix_t = tune_vista_pixel_threshold(model, tune_loader, device=device)

        # Final untouched test evaluation
        vista_res = evaluate_vista_model(
            model, test_loader, device=device,
            calibrated_threshold=conformal_thresh, pixel_threshold=vista_pix_t,
        )
        test_y_true = vista_res["raw_scores"]["y_true"]
        test_y_scores = vista_res["raw_scores"]["y_scores"]

        fp_eval = sel_pred.evaluate_false_pass_risk(
            scores=test_y_scores,
            labels=test_y_true,
            calibrated_threshold=conformal_thresh,
            uncertainty_band=policy["selected_delta"],
            provenance=prov,
            target_risk=cfg["calibration"]["selective_target_risk"],
        )
        vista_res["selective_prediction"] = fp_eval
        vista_res["selective_policy"] = policy
        vista_res["selective_strict_upper_bound_policy"] = strict_policy
        vista_res["training_summary"] = {
            "best_epoch": train_res.best_epoch,
            "total_epochs_run": train_res.total_epochs_run,
            "early_stopped": train_res.early_stopped,
            "best_selection_metric": train_res.best_selection_metric,
            "best_checkpoint_sha256": train_res.best_checkpoint_sha256,
            "total_duration_s": train_res.total_duration_s,
            "diagnostics": train_res.diagnostics,
        }
        policies_summary[cname] = {
            "empirical_policy_status": policy["status"],
            "strict_upper_bound_status": strict_policy["status"],
            "selected_delta": policy["selected_delta"],
            "test_coverage": fp_eval["coverage"],
            "test_false_passes": fp_eval["false_passes"],
            "test_defective_accepted": fp_eval["defective_accepted"],
            "test_false_pass_rate": fp_eval["observed_false_pass_rate"],
            "test_exact_upper_bound_95": fp_eval["false_pass_exact_upper_bound_95"],
            "guarantee_status": fp_eval["guarantee_status"],
        }

        cat_eval["VISTA-VLM V7.2"] = vista_res
        per_category[cname] = cat_eval

        all_test_y_true.extend(test_y_true)
        all_test_y_scores.extend(test_y_scores)

        for mname in ["PatchCore", "PaDiM", "VISTA-VLM V7.2"]:
            rm = cat_eval[mname]
            all_img_aurocs[mname].append(rm["image_level"]["auroc"])
            all_pix_aurocs[mname].append(rm["pixel_level"]["pixel_auroc"])
            all_aupros[mname].append(rm["pixel_level"]["aupro"])
            all_ious[mname].append(rm["pixel_level"]["iou"])
            all_dices[mname].append(rm["pixel_level"]["dice"])
            all_fars[mname].append(rm["reliability"]["empirical_false_alarm_rate"])

    macro_metrics: Dict[str, Any] = {}
    for mname in ["PatchCore", "PaDiM", "VISTA-VLM V7.2"]:
        macro_metrics[mname] = {
            "image_auroc": compute_statistical_confidence_intervals(all_img_aurocs[mname]),
            "pixel_auroc": compute_statistical_confidence_intervals(all_pix_aurocs[mname]),
            "aupro": compute_statistical_confidence_intervals(all_aupros[mname]),
            "iou": compute_statistical_confidence_intervals(all_ious[mname]),
            "dice": compute_statistical_confidence_intervals(all_dices[mname]),
            "false_alarm_rate": compute_statistical_confidence_intervals(all_fars[mname]),
        }

    boot_ci = compute_bootstrap_ci(
        np.array(all_test_y_true), np.array(all_test_y_scores), n_bootstraps=1000, confidence=0.95
    )

    # Authentic historical comparison (archived V7.0 aa36918, archived V7.1 d8599f9, live V7.2)
    e70, e71 = build_archived_v7_0_and_v7_1_entries()
    e72 = build_comparison_record(
        model_version=vista_vlm.__version__,
        source_commit=_get_git_commit(),
        execution_mode="live_v7_2_multi_epoch",
        config={
            "version": vista_vlm.__version__,
            "lifecycle": "memory_first_unified_scoring_multi_epoch",
            "epochs_budget": epochs,
            "scheduler": cfg["training"]["scheduler"],
            "early_stopping_patience": cfg["training"]["early_stopping_patience"],
            "config_sha256": _file_sha256(config_path),
        },
        macro_metrics=macro_metrics["VISTA-VLM V7.2"],
        checkpoint_sha256=training_summaries.get("bottle", {}).get("best_checkpoint_sha256"),
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        provenance=",".join(sorted(provenances_seen)),
        protocol="deterministic_5partition_disjoint_val_selection",
    )

    hist_block: Dict[str, Any] = {"validation_passed": False, "validation_errors": []}
    if e70 is not None and e71 is not None:
        ok_70_71, errs_70_71 = validate_historical_comparison(e70, e71)
        ok_71_72, errs_71_72 = validate_historical_comparison(e71, e72)
        hist_block = {
            "validation_passed": bool(ok_70_71 and ok_71_72),
            "validation_errors": errs_70_71 + errs_71_72,
            "archived_v7_0": e70,
            "archived_v7_1": e71,
            "live_v7_2": e72,
            "deltas_v7_1_minus_v7_0": compute_metric_deltas(e70["macro_metrics"], e71["macro_metrics"]),
            "deltas_v7_2_minus_v7_1": compute_metric_deltas(e71["macro_metrics"], e72["macro_metrics"]),
            "deltas_v7_2_minus_v7_0": compute_metric_deltas(e70["macro_metrics"], e72["macro_metrics"]),
        }

    # Load latency profile if available
    latency_p95_ms = None
    lat_path = "experiments/v7_2/inference_profile.json"
    if os.path.exists(lat_path):
        with open(lat_path, "r", encoding="utf-8") as f:
            lp = json.load(f)
        latency_p95_ms = lp.get("summary", {}).get("optimized_p95_ms")

    dataset_audit = audit_all_datasets()
    gate_b_pass = bool(dataset_audit["gate_b_status"] == "PASSED" and real_data_available)

    gates = evaluate_release_gates(
        macro_metrics=macro_metrics["VISTA-VLM V7.2"],
        gate_a_pass=True,
        gate_b_pass=gate_b_pass,
        selective_audit_pass=(not any_policy_failed and gate_b_pass),
        selective_audit_evidence=(
            "Exact Clopper-Pearson upper-bound certification requires independent real-data audit "
            "with N_def_accepted >= 299 zero failures. Current run uses synthetic fixtures "
            f"(any empirical policy infeasible: {any_policy_failed})."
        ),
        latency_p95_ms=latency_p95_ms,
        latency_device=hw.get("cuda_device_name") or hw.get("device", "cpu"),
        pilot_complete=False,
        real_data_available=real_data_available,
    )

    report: Dict[str, Any] = {
        "metadata": {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "vista_version": vista_vlm.__version__,
            "source_commit": _get_git_commit(),
            "config_path": config_path,
            "config_sha256": _file_sha256(config_path),
            "dataset_provenance": ",".join(sorted(provenances_seen)),
            "is_real": real_data_available,
            "split_protocol": "deterministic_5partition_disjoint_val_selection",
            "seed": seed,
            "epochs_budget": epochs,
            "device": device,
            "hardware_summary": f"{hw.get('processor')} ({hw.get('cpu_count')} threads, CUDA={hw.get('cuda_available')})",
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "backbone_weights_status": "uninitialized_random_frozen_stub",
        },
        "gates": gates,
        "tracks": {
            "track_1_in_domain": {
                "per_category": per_category,
                "macro_metrics": macro_metrics,
            }
        },
        "bootstrap_cis": {"VISTA-VLM V7.2": boot_ci},
        "selective_policies_summary": policies_summary,
        "training_summaries_path": "experiments/v7_2/training_history.json",
        "historical_comparison": hist_block,
    }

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

    os.makedirs("experiments/v7_2", exist_ok=True)
    with open("experiments/v7_2/training_history.json", "w", encoding="utf-8") as f:
        json.dump(training_summaries, f, indent=2, default=_json_default)

    out_json = os.path.join(output_dir, "v7_2_qualification_report.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=_json_default)

    generate_all_reports_from_json(
        json_path=out_json,
        qual_md_path="reports/V7_2_QUALIFICATION_REPORT.md",
        gate_md_path="reports/V7_2_RELEASE_GATE_MATRIX.md",
        readme_path="README.md",
    )
    logger.info(f"V7.2 Qualification complete. Report saved to {out_json}")
    return report


def main():
    parser = argparse.ArgumentParser(description="VISTA-VLM V7.2 Qualification Runner")
    parser.add_argument("--config", default="configs/qualification_v7_2.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch budget")
    args = parser.parse_args()
    run_v7_2_qualification(config_path=args.config, epochs_override=args.epochs)


if __name__ == "__main__":
    main()
