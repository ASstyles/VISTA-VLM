#!/usr/bin/env python3
"""
Evaluates saved V7.2 multi-epoch checkpoints without retraining and generates
the single-source-of-truth qualification JSON, release gate matrix, report,
training history artifact, and README gate summary block.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import vista_vlm
from scripts.acquire_datasets import audit_all_datasets
from scripts.run_v7_2_qualification import _partition_disjoint_loaders
from vista_vlm.calibration.conformal import ConformalCalibrator
from vista_vlm.calibration.selective import SelectivePredictor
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
from vista_vlm.training.trainer import diagnose_training_history, set_deterministic_seed


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def main() -> None:
    cfg_path = "configs/qualification_v7_2.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["training"]["seed"])
    set_deterministic_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hw = get_hardware_summary(device)
    cats = cfg["tracks"]["track_1_in_domain"]["categories"]

    metric_keys = ["image_auroc", "pixel_auroc", "aupro", "iou", "dice", "false_alarm_rate"]
    all_m = {m: {k: [] for k in metric_keys} for m in ["PatchCore", "PaDiM", "VISTA-VLM V7.2"]}
    per_cat, train_sums, pol_sums = {}, {}, {}
    yt_all, ys_all = [], []
    provs = set()
    real_avail = False
    any_pol_fail = False

    for ci in cats:
        cn, dn = ci["name"], ci["dataset"]
        print(f"Evaluating saved checkpoint: {dn}/{cn}...", flush=True)
        tr_l, _sel_l, cal_l, tune_l, test_l, prov, is_real, counts = _partition_disjoint_loaders(
            ci, image_size=cfg["model"]["image_size"], batch_size=cfg["training"]["batch_size"]
        )
        if is_real:
            real_avail = True
        provs.add(prov)
        ce = {"provenance": prov, "is_real": is_real, "partition_counts": counts}

        pc = PatchCore(coreset_ratio=0.1, n_neighbors=3)
        pc.fit(tr_l, device=device)
        pci, pcp = calibrate_baseline_thresholds(pc, tune_l, "patchcore", device=device, category=cn)
        ce["PatchCore"] = evaluate_baseline_model(
            pc, test_l, "patchcore", device=device, category=cn,
            calibrated_threshold=pci, pixel_threshold=pcp,
        )

        pd = PaDiM(d_reduced=100)
        pd.fit(tr_l, device=device)
        pdi, pdp = calibrate_baseline_thresholds(pd, tune_l, "padim", device=device, category=cn)
        ce["PaDiM"] = evaluate_baseline_model(
            pd, test_l, "padim", device=device, category=cn,
            calibrated_threshold=pdi, pixel_threshold=pdp,
        )

        ckpt = os.path.join("checkpoints/v7_2", f"vista_{dn}_{cn}_v7_2.pth")
        pol_p = os.path.join("checkpoints/v7_2", f"policy_{dn}_{cn}.json")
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
            category=cn,
        ).to(device)
        meta = model.load_checkpoint(ckpt, device=device, strict=False)
        ckpt_sha = _file_sha256(ckpt)
        hist = meta.get("training_history", [])
        diag = diagnose_training_history(hist)
        train_sums[cn] = {
            "best_epoch": meta.get("best_epoch"),
            "best_selection_metric": meta.get("best_selection_metric"),
            "best_checkpoint_path": ckpt,
            "best_checkpoint_sha256": ckpt_sha,
            "history": hist,
            "diagnostics": diag,
        }

        model.eval()
        cal = ConformalCalibrator(target_false_alarm_rate=cfg["calibration"]["target_false_alarm_rate"])
        cal_s = []
        with torch.inference_mode():
            for b in cal_l:
                cal_s.extend(model(b["image"].to(device))["image_score"].cpu().numpy().tolist())
        tau = cal.fit(cal_s, category=cn)

        sel_p = SelectivePredictor(confidence_level=cfg["calibration"]["selective_confidence_level"])
        pol = sel_p.load_policy(pol_p)
        if pol.get("selected_delta") is None:
            any_pol_fail = True

        tune_s, tune_y = [], []
        with torch.inference_mode():
            for b in tune_l:
                tune_s.extend(model(b["image"].to(device))["image_score"].cpu().numpy().tolist())
                tune_y.extend([int(x) for x in b["label"].cpu().numpy().tolist()])

        strict_pol = SelectivePredictor(
            confidence_level=cfg["calibration"]["selective_confidence_level"]
        ).optimize_operating_point(
            tune_s, tune_y, calibrated_threshold=tau,
            target_risk=cfg["calibration"]["selective_target_risk"],
            min_coverage=cfg["calibration"]["selective_min_coverage"],
            enforce_upper_bound=True, category=cn, provenance=prov,
        )

        pix_t = tune_vista_pixel_threshold(model, tune_l, device=device)
        vr = evaluate_vista_model(model, test_l, device=device, calibrated_threshold=tau, pixel_threshold=pix_t)
        fp = sel_p.evaluate_false_pass_risk(
            vr["raw_scores"]["y_scores"], vr["raw_scores"]["y_true"],
            calibrated_threshold=tau, uncertainty_band=pol.get("selected_delta"),
            provenance=prov, target_risk=cfg["calibration"]["selective_target_risk"],
        )
        vr["selective_prediction"] = fp
        vr["selective_policy"] = pol
        vr["selective_strict_upper_bound_policy"] = strict_pol
        vr["training_summary"] = {
            "best_epoch": meta.get("best_epoch"),
            "best_checkpoint_sha256": ckpt_sha,
            "total_epochs_run": len(hist),
            "diagnostics": diag,
        }
        ce["VISTA-VLM V7.2"] = vr
        per_cat[cn] = ce

        pol_sums[cn] = {
            "empirical_policy_status": pol["status"],
            "strict_upper_bound_status": strict_pol["status"],
            "selected_delta": pol.get("selected_delta"),
            "test_coverage": fp["coverage"],
            "test_false_passes": fp["false_passes"],
            "test_defective_accepted": fp["defective_accepted"],
            "test_false_pass_rate": fp["observed_false_pass_rate"],
            "test_exact_upper_bound_95": fp["false_pass_exact_upper_bound_95"],
            "guarantee_status": fp["guarantee_status"],
        }
        yt_all.extend(vr["raw_scores"]["y_true"])
        ys_all.extend(vr["raw_scores"]["y_scores"])
        for mn in ["PatchCore", "PaDiM", "VISTA-VLM V7.2"]:
            r = ce[mn]
            all_m[mn]["image_auroc"].append(r["image_level"]["auroc"])
            all_m[mn]["pixel_auroc"].append(r["pixel_level"]["pixel_auroc"])
            all_m[mn]["aupro"].append(r["pixel_level"]["aupro"])
            all_m[mn]["iou"].append(r["pixel_level"]["iou"])
            all_m[mn]["dice"].append(r["pixel_level"]["dice"])
            all_m[mn]["false_alarm_rate"].append(r["reliability"]["empirical_false_alarm_rate"])

    macro = {mn: {k: compute_statistical_confidence_intervals(v) for k, v in d.items()} for mn, d in all_m.items()}
    boot = compute_bootstrap_ci(np.array(yt_all), np.array(ys_all), n_bootstraps=1000, confidence=0.95)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    e70, e71 = build_archived_v7_0_and_v7_1_entries()
    e72 = build_comparison_record(
        vista_vlm.__version__, commit, "live_v7_2_multi_epoch",
        {
            "version": vista_vlm.__version__,
            "lifecycle": "memory_first_unified_scoring_multi_epoch",
            "epochs_budget": 5,
            "scheduler": "cosine",
            "config_sha256": _file_sha256(cfg_path),
        },
        macro["VISTA-VLM V7.2"],
        checkpoint_sha256=train_sums["bottle"]["best_checkpoint_sha256"],
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        provenance=",".join(sorted(provs)),
        protocol="deterministic_5partition_disjoint_val_selection",
    )
    ok1, er1 = validate_historical_comparison(e70, e71)
    ok2, er2 = validate_historical_comparison(e71, e72)
    hist_block = {
        "validation_passed": bool(ok1 and ok2),
        "validation_errors": er1 + er2,
        "archived_v7_0": e70,
        "archived_v7_1": e71,
        "live_v7_2": e72,
        "deltas_v7_1_minus_v7_0": compute_metric_deltas(e70["macro_metrics"], e71["macro_metrics"]),
        "deltas_v7_2_minus_v7_1": compute_metric_deltas(e71["macro_metrics"], e72["macro_metrics"]),
        "deltas_v7_2_minus_v7_0": compute_metric_deltas(e70["macro_metrics"], e72["macro_metrics"]),
    }

    with open("experiments/v7_2/inference_profile.json", "r", encoding="utf-8") as f:
        lp = json.load(f)
    da = audit_all_datasets()
    gb = bool(da["gate_b_status"] == "PASSED" and real_avail)
    gates = evaluate_release_gates(
        macro["VISTA-VLM V7.2"],
        gate_a_pass=True,
        gate_b_pass=gb,
        selective_audit_pass=(not any_pol_fail and gb),
        selective_audit_evidence=(
            "Exact Clopper-Pearson upper-bound certification requires independent real-data audit "
            f"with N_def_accepted >= 299 zero failures. Synthetic run any_policy_infeasible={any_pol_fail}."
        ),
        latency_p95_ms=lp["summary"]["optimized_p95_ms"],
        latency_device=hw["device"],
        pilot_complete=False,
        real_data_available=real_avail,
    )

    hw_str = f"{hw['processor']} ({hw['cpu_count']} threads, CUDA={hw['cuda_available']})"
    rep = {
        "metadata": {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "vista_version": vista_vlm.__version__,
            "source_commit": commit,
            "config_path": cfg_path,
            "config_sha256": _file_sha256(cfg_path),
            "dataset_provenance": ",".join(sorted(provs)),
            "is_real": real_avail,
            "split_protocol": "deterministic_5partition_disjoint_val_selection",
            "seed": seed,
            "epochs_budget": 5,
            "device": device,
            "hardware_summary": hw_str,
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "backbone_weights_status": "uninitialized_random_frozen_stub",
        },
        "gates": gates,
        "tracks": {"track_1_in_domain": {"per_category": per_cat, "macro_metrics": macro}},
        "bootstrap_cis": {"VISTA-VLM V7.2": boot},
        "selective_policies_summary": pol_sums,
        "training_summaries_path": "experiments/v7_2/training_history.json",
        "historical_comparison": hist_block,
    }

    os.makedirs("experiments/v7_2", exist_ok=True)
    os.makedirs("reports/v7_qualification", exist_ok=True)
    with open("experiments/v7_2/training_history.json", "w", encoding="utf-8") as f:
        json.dump(train_sums, f, indent=2, default=_json_default)
    out_j = "reports/v7_qualification/v7_2_qualification_report.json"
    with open(out_j, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, default=_json_default)
    generate_all_reports_from_json(
        out_j,
        "reports/V7_2_QUALIFICATION_REPORT.md",
        "reports/V7_2_RELEASE_GATE_MATRIX.md",
        "README.md",
    )
    print("DONE!")
    print("MACRO VISTA V7.2:", json.dumps(macro["VISTA-VLM V7.2"], indent=2))
    print("POLICIES:", json.dumps(pol_sums, indent=2))
    print("HIST_OK:", hist_block["validation_passed"], hist_block["validation_errors"])


if __name__ == "__main__":
    main()
