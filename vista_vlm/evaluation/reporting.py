"""
VISTA-VLM V7.4 Authoritative Scientific Reporting & Statistical Validation Pipeline.
=====================================================================================
Single source of truth for converting raw experiment JSON artifacts into verified
statistical summaries, paired model comparisons, Gate A–G release matrices, and
publication-ready Markdown reports.

Scientific Guarantees:
  1. Strict schema & provenance validation: rejects real-data artifacts missing
     required per_category, macro_metrics, sample counts, or provenance fields.
  2. Never conflates pooled image-level AUROC with macro-category AUROC.
  3. Hierarchical / category-stratified bootstrap (default 1,000 resamples) for
     macro-category AUROC & AP confidence intervals — preserves category grouping
     and respects intra-category correlation.
  4. Sample-weighted aggregation reported explicitly alongside unweighted macro.
  5. Paired model comparisons (delta, 95% stratified bootstrap CI, Wilcoxon test).
  6. Deterministic Gate A–G recomputation strictly from raw machine evidence.
     Never hardcodes Gate A = PASS or marks Gate B = BLOCKED when verified real
     data was actually evaluated.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score

from vista_vlm.utils.provenance import REQUIRED_PROVENANCE_FIELDS

REPORTING_PIPELINE_VERSION = "8.0.0"

README_START_MARKER = "<!-- AUTO-GENERATED-GATES:START -->"
README_END_MARKER = "<!-- AUTO-GENERATED-GATES:END -->"

# Formal V7.4 research target thresholds (frozen BEFORE viewing test results)
QUALIFICATION_TARGETS: Dict[str, float] = {
    "image_auroc": 0.98,
    "pixel_auroc": 0.99,
    "aupro": 0.92,
    "iou": 0.68,
    "dice": 0.80,
    "false_alarm_rate_max": 0.05,
    "selective_fp_upper_bound_max": 0.01,
    "selective_confidence_level": 0.95,
    "selective_min_coverage": 0.50,
    "p95_latency_ms_max": 100.0,
}

# Extended provenance fields required on V7.4 real-data qualification artifacts
V7_4_EXTRA_PROVENANCE_FIELDS = [
    "dataset_archive_sha256",
    "runtime_seconds",
    "split_protocol",
    "sample_count",
]


def _safe_auroc(y_true: np.ndarray, y_scores: np.ndarray) -> Optional[float]:
    if len(y_true) < 2 or len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, y_scores))


def _safe_ap(y_true: np.ndarray, y_scores: np.ndarray) -> Optional[float]:
    if len(y_true) < 2 or len(np.unique(y_true)) < 2:
        return None
    return float(average_precision_score(y_true, y_scores))


def compute_category_stratified_bootstrap(
    per_category_scores: Dict[str, Dict[str, List[float]]],
    n_bootstraps: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
    resample_categories: bool = True,
) -> Dict[str, Any]:
    """
    Hierarchical / category-stratified bootstrap for macro-category AUROC and AP.

    Within each bootstrap replicate:
      - If `resample_categories=True`: draws K categories with replacement (captures
        between-category generalization variance), AND within each drawn category
        draws normal and defective samples separately with replacement (preserves
        class balance and intra-category score calibration).
      - If `resample_categories=False`: keeps all K categories fixed and resamples
        normal/defective images independently within each category (fixed-category CI).

    Never pools raw unnormalized scores across heterogeneous categories.
    """
    cats = sorted(per_category_scores.keys())
    valid_cats: List[Tuple[str, np.ndarray, np.ndarray]] = []
    for c in cats:
        yt = np.asarray(per_category_scores[c]["y_true"], dtype=int)
        ys = np.asarray(per_category_scores[c]["y_scores"], dtype=float)
        if np.any(yt == 0) and np.any(yt == 1):
            valid_cats.append((c, yt, ys))

    if not valid_cats:
        return {
            "method": "hierarchical_category_stratified_bootstrap" if resample_categories else "fixed_category_stratified_bootstrap",
            "n_categories": 0,
            "n_bootstraps": 0,
            "confidence": confidence,
            "is_provisional": True,
            "macro_auroc": {"point": None, "mean": None, "std": None, "ci_lower": None, "ci_upper": None},
            "macro_ap": {"point": None, "mean": None, "std": None, "ci_lower": None, "ci_upper": None},
        }

    # Exact point estimates (unweighted macro across valid categories)
    point_aurocs = [float(roc_auc_score(yt, ys)) for _, yt, ys in valid_cats]
    point_aps = [float(average_precision_score(yt, ys)) for _, yt, ys in valid_cats]
    point_macro_auroc = float(np.mean(point_aurocs))
    point_macro_ap = float(np.mean(point_aps))

    # Pre-split normal & anomalous index arrays per category
    cat_pools = []
    for _, yt, ys in valid_cats:
        idx0 = np.where(yt == 0)[0]
        idx1 = np.where(yt == 1)[0]
        cat_pools.append((yt, ys, idx0, idx1))

    k_cats = len(cat_pools)
    rng = np.random.RandomState(seed)
    boot_macro_aurocs: List[float] = []
    boot_macro_aps: List[float] = []

    for _ in range(n_bootstraps):
        chosen = rng.choice(k_cats, size=k_cats, replace=True) if resample_categories else np.arange(k_cats)
        rep_aurocs: List[float] = []
        rep_aps: List[float] = []
        for ci in chosen:
            yt, ys, idx0, idx1 = cat_pools[int(ci)]
            s0 = rng.choice(idx0, size=len(idx0), replace=True)
            s1 = rng.choice(idx1, size=len(idx1), replace=True)
            idx = np.concatenate([s0, s1])
            yt_b = yt[idx]
            ys_b = ys[idx]
            rep_aurocs.append(float(roc_auc_score(yt_b, ys_b)))
            rep_aps.append(float(average_precision_score(yt_b, ys_b)))
        boot_macro_aurocs.append(float(np.mean(rep_aurocs)))
        boot_macro_aps.append(float(np.mean(rep_aps)))

    alpha_tail = (1.0 - confidence) / 2.0
    lo_pct = 100.0 * alpha_tail
    hi_pct = 100.0 * (1.0 - alpha_tail)

    return {
        "method": "hierarchical_category_stratified_bootstrap" if resample_categories else "fixed_category_stratified_bootstrap",
        "n_categories": k_cats,
        "n_bootstraps": len(boot_macro_aurocs),
        "confidence": confidence,
        "is_provisional": bool(len(boot_macro_aurocs) < 1000 or k_cats < 12),
        "macro_auroc": {
            "point": round(point_macro_auroc, 4),
            "mean": round(float(np.mean(boot_macro_aurocs)), 4),
            "std": round(float(np.std(boot_macro_aurocs)), 4),
            "ci_lower": round(float(np.percentile(boot_macro_aurocs, lo_pct)), 4),
            "ci_upper": round(float(np.percentile(boot_macro_aurocs, hi_pct)), 4),
        },
        "macro_ap": {
            "point": round(point_macro_ap, 4),
            "mean": round(float(np.mean(boot_macro_aps)), 4),
            "std": round(float(np.std(boot_macro_aps)), 4),
            "ci_lower": round(float(np.percentile(boot_macro_aps, lo_pct)), 4),
            "ci_upper": round(float(np.percentile(boot_macro_aps, hi_pct)), 4),
        },
    }


def compute_sample_weighted_metrics(
    per_category: Dict[str, Any],
    model_name: str,
) -> Dict[str, Any]:
    """Computes sample-count-weighted averages across categories with explicit denominators."""
    metrics_keys = {
        "image_auroc": ("image_level", "auroc"),
        "image_ap": ("image_level", "average_precision"),
        "pixel_auroc": ("pixel_level", "pixel_auroc"),
        "aupro": ("pixel_level", "aupro"),
        "iou": ("pixel_level", "iou"),
        "dice": ("pixel_level", "dice"),
        "false_alarm_rate": ("reliability", "empirical_false_alarm_rate"),
    }
    weighted: Dict[str, Any] = {}
    total_samples = 0
    for cname, cdata in per_category.items():
        if model_name not in cdata:
            continue
        pcounts = cdata.get("partition_counts", {})
        n_test = int(pcounts.get("test", 0))
        if n_test <= 0:
            raw = cdata[model_name].get("raw_scores", {})
            n_test = len(raw.get("y_true", []))
        total_samples += max(0, n_test)

    weighted["total_test_samples"] = total_samples
    for out_key, (sec, field) in metrics_keys.items():
        num = 0.0
        den = 0.0
        for cname, cdata in per_category.items():
            m = cdata.get(model_name)
            if not m or sec not in m or field not in m[sec]:
                continue
            val = m[sec][field]
            if val is None or not math.isfinite(float(val)):
                continue
            pcounts = cdata.get("partition_counts", {})
            w = float(pcounts.get("test", 0))
            if w <= 0:
                w = float(len(m.get("raw_scores", {}).get("y_true", [])))
            if w <= 0:
                w = 1.0
            num += float(val) * w
            den += w
        weighted[out_key] = round(num / den, 4) if den > 0 else None
    return weighted


def compute_paired_model_comparison(
    per_category: Dict[str, Any],
    model_a: str,
    model_b: str,
    n_bootstraps: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Paired statistical comparison of `model_a` minus `model_b` on identical categories
    and identical image samples (where raw_scores exist).
    Reports:
      - per-category delta (A - B)
      - macro delta (mean across categories)
      - win / tie / loss counts (tolerance 1e-4)
      - paired stratified bootstrap 95% CI on macro AUROC delta
      - Wilcoxon signed-rank p-value across categories (when K >= 5 non-zero diffs)
    """
    cat_deltas_img: Dict[str, float] = {}
    cat_deltas_pix: Dict[str, float] = {}
    cat_deltas_iou: Dict[str, float] = {}
    paired_raw: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    for cname in sorted(per_category.keys()):
        cdata = per_category[cname]
        ma = cdata.get(model_a)
        mb = cdata.get(model_b)
        if not ma or not mb:
            continue
        da = None if (ma["image_level"]["auroc"] is None or mb["image_level"]["auroc"] is None) else float(ma["image_level"]["auroc"]) - float(mb["image_level"]["auroc"])
        if da is None:
            continue
        cat_deltas_img[cname] = round(da, 4)
        pa = ma["pixel_level"]["pixel_auroc"]
        pb = mb["pixel_level"]["pixel_auroc"]
        if pa is not None and pb is not None:
            cat_deltas_pix[cname] = round(float(pa) - float(pb), 4)
        ia = ma["pixel_level"]["iou"]
        ib = mb["pixel_level"]["iou"]
        if ia is not None and ib is not None:
            cat_deltas_iou[cname] = round(float(ia) - float(ib), 4)

        ra = ma.get("raw_scores", {})
        rb = mb.get("raw_scores", {})
        yta = np.asarray(ra.get("y_true", []), dtype=int)
        ytb = np.asarray(rb.get("y_true", []), dtype=int)
        ysa = np.asarray(ra.get("y_scores", []), dtype=float)
        ysb = np.asarray(rb.get("y_scores", []), dtype=float)
        if len(yta) > 0 and len(yta) == len(ytb) and np.array_equal(yta, ytb) and len(np.unique(yta)) == 2:
            paired_raw.append((yta, ysa, ysb))

    if not cat_deltas_img:
        return {"model_a": model_a, "model_b": model_b, "n_categories": 0, "error": "No overlapping categories"}

    vals = list(cat_deltas_img.values())
    wins = sum(1 for v in vals if v > 1e-4)
    losses = sum(1 for v in vals if v < -1e-4)
    ties = len(vals) - wins - losses

    # Wilcoxon signed-rank test on per-category image AUROC differences
    non_zero = [v for v in vals if abs(v) > 1e-6]
    wilcoxon_p = None
    if len(non_zero) >= 5:
        try:
            _, p = wilcoxon(non_zero)
            wilcoxon_p = round(float(p), 6)
        except Exception:
            wilcoxon_p = None

    # Paired category-stratified bootstrap CI for macro Image AUROC delta
    boot_ci = None
    if paired_raw:
        rng = np.random.RandomState(seed)
        k_cats = len(paired_raw)
        deltas_boot: List[float] = []
        pools = [(yt, ysa, ysb, np.where(yt == 0)[0], np.where(yt == 1)[0]) for yt, ysa, ysb in paired_raw]
        for _ in range(n_bootstraps):
            chosen = rng.choice(k_cats, size=k_cats, replace=True)
            rep_d: List[float] = []
            for ci in chosen:
                yt, ysa, ysb, i0, i1 = pools[int(ci)]
                s0 = rng.choice(i0, size=len(i0), replace=True)
                s1 = rng.choice(i1, size=len(i1), replace=True)
                idx = np.concatenate([s0, s1])
                rep_d.append(float(roc_auc_score(yt[idx], ysa[idx])) - float(roc_auc_score(yt[idx], ysb[idx])))
            deltas_boot.append(float(np.mean(rep_d)))
        alpha_tail = (1.0 - confidence) / 2.0
        boot_ci = {
            "mean_delta": round(float(np.mean(deltas_boot)), 4),
            "ci_lower": round(float(np.percentile(deltas_boot, 100.0 * alpha_tail)), 4),
            "ci_upper": round(float(np.percentile(deltas_boot, 100.0 * (1.0 - alpha_tail))), 4),
            "n_bootstraps": len(deltas_boot),
            "confidence": confidence,
        }

    return {
        "model_a": model_a,
        "model_b": model_b,
        "n_categories": len(vals),
        "macro_image_auroc_delta": round(float(np.mean(vals)), 4),
        "macro_pixel_auroc_delta": round(float(np.mean(list(cat_deltas_pix.values()))), 4) if cat_deltas_pix else None,
        "macro_iou_delta": round(float(np.mean(list(cat_deltas_iou.values()))), 4) if cat_deltas_iou else None,
        "win_tie_loss_image_auroc": {"wins": wins, "ties": ties, "losses": losses},
        "wilcoxon_p_value_image_auroc": wilcoxon_p,
        "paired_stratified_bootstrap_delta_ci": boot_ci,
        "per_category_image_auroc_delta": cat_deltas_img,
    }


def compute_pooled_metrics_explicit(
    per_category_scores: Dict[str, Dict[str, List[float]]],
) -> Dict[str, Any]:
    """
    Computes pooled image-level AUROC/AP across concatenated samples.
    EXPLICITLY tagged `metric_scope='pooled_cross_category_diagnostic_only'` because
    heterogeneous category score distributions distort pooled ROC rankings.
    """
    all_yt: List[int] = []
    all_ys: List[float] = []
    for c in sorted(per_category_scores.keys()):
        all_yt.extend(int(x) for x in per_category_scores[c]["y_true"])
        all_ys.extend(float(x) for x in per_category_scores[c]["y_scores"])
    yt = np.asarray(all_yt, dtype=int)
    ys = np.asarray(all_ys, dtype=float)
    auroc = _safe_auroc(yt, ys)
    ap = _safe_ap(yt, ys)
    return {
        "metric_scope": "pooled_cross_category_diagnostic_only",
        "warning": (
            "Pooled image-level metrics concatenate scores from distinct categories with "
            "different baseline score distributions. NEVER treat pooled AUROC as macro-category AUROC."
        ),
        "sample_count": len(yt),
        "pooled_image_auroc": round(auroc, 4) if auroc is not None else None,
        "pooled_image_ap": round(ap, 4) if ap is not None else None,
    }


def validate_experiment_artifact(
    artifact: Dict[str, Any],
    *,
    require_real: bool = False,
    require_pretrained: bool = False,
    require_clean_git: bool = False,
    expected_categories: Optional[List[str]] = None,
) -> Tuple[bool, List[str]]:
    """
    Validates raw experiment JSON schema, provenance completeness, category coverage,
    and metric integrity. Fails loudly if `per_category` or `macro_metrics` are empty
    or inconsistent.
    """
    errors: List[str] = []
    if not isinstance(artifact, dict):
        return False, ["ARTIFACT_NOT_DICT: Root JSON object must be a dictionary."]

    meta = artifact.get("metadata")
    if not isinstance(meta, dict):
        errors.append("MISSING_SECTION: 'metadata' dict is required.")
        meta = {}
    else:
        for f in REQUIRED_PROVENANCE_FIELDS:
            if f not in meta or meta[f] is None or meta[f] == "":
                errors.append(f"MISSING_PROVENANCE: metadata.{f} is absent or empty.")
        if require_clean_git and meta.get("git_dirty", True):
            errors.append("DIRTY_TREE: Final qualification requires git_dirty=False.")
        if require_pretrained and meta.get("backbone_weights_status") != "pretrained_verified":
            errors.append(
                f"INVALID_BACKBONE: Expected 'pretrained_verified', got '{meta.get('backbone_weights_status')}'."
            )
        if require_real and not meta.get("is_real", False):
            errors.append("SYNTHETIC_IN_REAL_GATE: metadata.is_real is False.")

    tracks = artifact.get("tracks")
    if not isinstance(tracks, dict) or "track_1_in_domain" not in tracks:
        errors.append("MISSING_SECTION: 'tracks.track_1_in_domain' is required.")
        return False, errors

    t1 = tracks["track_1_in_domain"]
    per_cat = t1.get("per_category")
    macro = t1.get("macro_metrics")
    if not isinstance(per_cat, dict) or len(per_cat) == 0:
        errors.append("EMPTY_PER_CATEGORY: 'tracks.track_1_in_domain.per_category' is empty.")
        per_cat = {}
    if not isinstance(macro, dict) or len(macro) == 0:
        errors.append("EMPTY_MACRO_METRICS: 'tracks.track_1_in_domain.macro_metrics' is empty.")
        macro = {}

    if expected_categories:
        present = {k.split("/")[-1] for k in per_cat.keys()}
        missing = sorted(set(expected_categories) - present)
        if missing:
            errors.append(f"MISSING_CATEGORIES: Expected {expected_categories}, missing {missing}.")

    # Validate each category has partition counts and metric fields
    for cname, cdata in per_cat.items():
        if not isinstance(cdata, dict):
            errors.append(f"INVALID_CATEGORY_ENTRY: {cname} is not a dict.")
            continue
        pcounts = cdata.get("partition_counts", {})
        if not pcounts or int(pcounts.get("test", 0)) <= 0:
            errors.append(f"INVALID_SAMPLE_COUNT: {cname} has missing or zero test partition count.")
        if require_real and not cdata.get("is_real", False):
            errors.append(f"NON_REAL_CATEGORY: {cname} is not marked is_real=True.")

    # Cross-check macro_metrics mean consistency against per_category (tol 1e-3)
    for model_name, m_macro in macro.items():
        if not isinstance(m_macro, dict) or "image_auroc" not in m_macro:
            errors.append(f"INCOMPLETE_MACRO: Model '{model_name}' missing image_auroc in macro_metrics.")
            continue
        cat_vals = [
            float(cdata[model_name]["image_level"]["auroc"])
            for cdata in per_cat.values()
            if model_name in cdata and "image_level" in cdata[model_name]
        ]
        if cat_vals:
            expected_mean = float(np.mean(cat_vals))
            reported_mean = float(m_macro["image_auroc"]["mean"])
            if abs(expected_mean - reported_mean) > 1e-3:
                errors.append(
                    f"MACRO_MISMATCH: '{model_name}' macro image_auroc reported={reported_mean:.4f} "
                    f"vs recomputed={expected_mean:.4f}."
                )

    return len(errors) == 0, errors


def recompute_macro_and_stats(
    per_category: Dict[str, Any],
    *,
    n_bootstraps: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Recomputes authoritative macro, sample-weighted, hierarchical-bootstrap,
    and explicit pooled-diagnostic statistics strictly from `per_category`.
    """
    from vista_vlm.evaluation.metrics import compute_statistical_confidence_intervals

    model_names: List[str] = []
    for cdata in per_category.values():
        for k, v in cdata.items():
            if isinstance(v, dict) and "image_level" in v and "pixel_level" in v and k not in model_names:
                model_names.append(k)

    macro_metrics: Dict[str, Any] = {}
    sample_weighted: Dict[str, Any] = {}
    stratified_boot: Dict[str, Any] = {}
    pooled_diag: Dict[str, Any] = {}

    for mn in model_names:
        img_a, pix_a, aupro_a, iou_a, dice_a, far_a = [], [], [], [], [], []
        per_cat_raw: Dict[str, Dict[str, List[float]]] = {}
        for cname in sorted(per_category.keys()):
            cdata = per_category[cname]
            m = cdata.get(mn)
            if not m:
                continue
            if m["image_level"].get("auroc") is not None:
                img_a.append(float(m["image_level"]["auroc"]))
            if m["pixel_level"].get("pixel_auroc") is not None:
                pix_a.append(float(m["pixel_level"]["pixel_auroc"]))
            if m["pixel_level"].get("aupro") is not None:
                aupro_a.append(float(m["pixel_level"]["aupro"]))
            if m["pixel_level"].get("iou") is not None:
                iou_a.append(float(m["pixel_level"]["iou"]))
            if m["pixel_level"].get("dice") is not None:
                dice_a.append(float(m["pixel_level"]["dice"]))
            if m["reliability"].get("empirical_false_alarm_rate") is not None:
                far_a.append(float(m["reliability"]["empirical_false_alarm_rate"]))
            raw = m.get("raw_scores", {})
            if raw.get("y_true") and raw.get("y_scores"):
                per_cat_raw[cname] = {"y_true": raw["y_true"], "y_scores": raw["y_scores"]}

        macro_metrics[mn] = {
            "image_auroc": compute_statistical_confidence_intervals(img_a),
            "pixel_auroc": compute_statistical_confidence_intervals(pix_a),
            "aupro": compute_statistical_confidence_intervals(aupro_a),
            "iou": compute_statistical_confidence_intervals(iou_a),
            "dice": compute_statistical_confidence_intervals(dice_a),
            "false_alarm_rate": compute_statistical_confidence_intervals(far_a),
        }
        sample_weighted[mn] = compute_sample_weighted_metrics(per_category, mn)
        if per_cat_raw:
            stratified_boot[mn] = compute_category_stratified_bootstrap(
                per_cat_raw, n_bootstraps=n_bootstraps, seed=seed, resample_categories=True
            )
            pooled_diag[mn] = compute_pooled_metrics_explicit(per_cat_raw)

    # Pairwise comparisons against primary VISTA model (Track A VISTA-Memory or VISTA-VLM)
    paired_comparisons: Dict[str, Any] = {}
    primary = next((m for m in model_names if m.startswith("VISTA-Memory") or m.startswith("VISTA-VLM") or m.startswith("VISTA-")), None)
    if primary:
        for other in model_names:
            if other == primary:
                continue
            paired_comparisons[f"{primary}__vs__{other}"] = compute_paired_model_comparison(
                per_category, primary, other, n_bootstraps=n_bootstraps, seed=seed
            )

    return {
        "model_names": model_names,
        "primary_model": primary,
        "macro_metrics": macro_metrics,
        "sample_weighted_metrics": sample_weighted,
        "hierarchical_bootstrap_cis": stratified_boot,
        "pooled_diagnostic_metrics": pooled_diag,
        "paired_comparisons": paired_comparisons,
    }


def evaluate_gates_from_evidence(
    *,
    macro_metrics: Dict[str, Any],
    real_data_available: bool,
    dataset_audit_status: str,  # "PASSED", "PARTIAL", "BLOCKED"
    dataset_audit_reason: str,
    categories_evaluated: int,
    expected_full_categories: int = 12,
    gate_a_status: str = "NOT_RUN",
    gate_a_evidence: str = "Automated CI/test verification status not supplied.",
    selective_audit_status: str = "FAIL",
    selective_audit_evidence: str = "",
    latency_p95_ms: Optional[float] = None,
    latency_device: str = "cpu",
    pilot_complete: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """
    Recomputes Gate A–G strictly from raw machine-readable evidence.
    Valid states: PASS, FAIL, PARTIAL, BLOCKED, NOT_RUN, RESTRICTED_ADVISORY_ONLY.
    """
    # Gate B: real industrial dataset validation
    if dataset_audit_status == "PASSED" and real_data_available:
        gb_status = "PASS"
    elif dataset_audit_status == "PARTIAL" or (real_data_available and categories_evaluated > 0):
        gb_status = "PARTIAL"
    else:
        gb_status = "BLOCKED"

    # Gate C: real-data detection & localization
    img_auroc = float(macro_metrics["image_auroc"]["mean"])
    pix_auroc = float(macro_metrics["pixel_auroc"]["mean"])
    aupro = float(macro_metrics["aupro"]["mean"])
    iou = float(macro_metrics["iou"]["mean"])
    dice = float(macro_metrics["dice"]["mean"])
    far = float(macro_metrics["false_alarm_rate"]["mean"])

    failed_criteria: List[str] = []
    if img_auroc < QUALIFICATION_TARGETS["image_auroc"]:
        failed_criteria.append(f"Image AUROC {img_auroc:.4f} < {QUALIFICATION_TARGETS['image_auroc']:.2f}")
    if pix_auroc < QUALIFICATION_TARGETS["pixel_auroc"]:
        failed_criteria.append(f"Pixel AUROC {pix_auroc:.4f} < {QUALIFICATION_TARGETS['pixel_auroc']:.2f}")
    if aupro < QUALIFICATION_TARGETS["aupro"]:
        failed_criteria.append(f"AUPRO {aupro:.4f} < {QUALIFICATION_TARGETS['aupro']:.2f}")
    if iou < QUALIFICATION_TARGETS["iou"]:
        failed_criteria.append(f"IoU {iou:.4f} < {QUALIFICATION_TARGETS['iou']:.2f}")
    if dice < QUALIFICATION_TARGETS["dice"]:
        failed_criteria.append(f"Dice {dice:.4f} < {QUALIFICATION_TARGETS['dice']:.2f}")
    if far > QUALIFICATION_TARGETS["false_alarm_rate_max"]:
        failed_criteria.append(f"FAR {far:.2%} > {QUALIFICATION_TARGETS['false_alarm_rate_max']:.0%}")

    if not real_data_available:
        gc_status = "BLOCKED"
        gc_evidence = (
            f"Real industrial data not evaluated (synthetic-only diagnostic: "
            f"Img AUROC={img_auroc:.4f}, Pix AUROC={pix_auroc:.4f}, AUPRO={aupro:.4f}, "
            f"IoU={iou:.4f}, Dice={dice:.4f}, FAR={far:.2%})."
        )
    elif failed_criteria:
        gc_status = "FAIL"
        scope_note = (
            f"Evaluated on {categories_evaluated}/{expected_full_categories} real categories. "
            if categories_evaluated < expected_full_categories
            else f"Evaluated on all {categories_evaluated} real categories. "
        )
        gc_evidence = scope_note + "Failed criteria: " + "; ".join(failed_criteria) + "."
    elif categories_evaluated < expected_full_categories:
        gc_status = "PARTIAL"
        gc_evidence = (
            f"Targets met on subset ({categories_evaluated}/{expected_full_categories} categories); "
            "full-dataset qualification pending."
        )
    else:
        gc_status = "PASS"
        gc_evidence = (
            f"All targets met on {categories_evaluated} real categories: "
            f"Img AUROC={img_auroc:.4f}, Pix AUROC={pix_auroc:.4f}, AUPRO={aupro:.4f}, "
            f"IoU={iou:.4f}, Dice={dice:.4f}, FAR={far:.2%}."
        )

    # Gate E: latency
    if latency_p95_ms is None:
        ge_status = "NOT_RUN"
        ge_evidence = "Inference latency benchmark not recorded."
    elif latency_p95_ms < QUALIFICATION_TARGETS["p95_latency_ms_max"]:
        ge_status = "PASS"
        ge_evidence = f"Warm P95 latency {latency_p95_ms:.2f} ms < 100.0 ms target on {latency_device}."
    else:
        ge_status = "FAIL"
        ge_evidence = f"Warm P95 latency {latency_p95_ms:.2f} ms >= 100.0 ms target on {latency_device}."

    return {
        "Gate_A_Software_Engineering": {"status": gate_a_status, "evidence": gate_a_evidence},
        "Gate_B_Real_Dataset_Validation": {"status": gb_status, "evidence": dataset_audit_reason},
        "Gate_C_Detection_Localization": {"status": gc_status, "failed_criteria": failed_criteria, "evidence": gc_evidence},
        "Gate_D_Selective_Risk_Policy": {
            "status": selective_audit_status if real_data_available else "BLOCKED",
            "evidence": selective_audit_evidence or "Independent selective-risk audit (<1% FP upper bound at 95% confidence) not satisfied.",
        },
        "Gate_E_Inference_Latency": {
            "status": ge_status,
            "p95_latency_ms": latency_p95_ms,
            "device": latency_device,
            "evidence": ge_evidence,
        },
        "Gate_F_Industrial_Pilot": {
            "status": "PASS" if pilot_complete else "BLOCKED",
            "evidence": (
                "Physical industrial pilot completed."
                if pilot_complete
                else "Requires physical manufacturing site deployment, camera/PLC integration, and shadow-mode validation."
            ),
        },
        "Gate_G_Functional_Safety": {
            "status": "RESTRICTED_ADVISORY_ONLY",
            "evidence": (
                "Non-safety-related advisory quality inspection software. No SIL (IEC 61508) or "
                "PL (ISO 13849-1) certification claimed. Hardware E-stops must remain independent."
            ),
        },
    }


def render_gate_matrix_markdown(gates: Dict[str, Dict[str, Any]], source_label: str = "") -> str:
    """Renders authoritative Release Gate Matrix Markdown table directly from computed gates."""
    lines = [
        "| Gate | Acceptance Requirement | Status | Machine-Generated Evidence |",
        "|---|---|:---:|---|",
    ]
    rows = [
        ("Gate_A_Software_Engineering", "Gate A", "Engineering, correctness, tests, CI & packaging"),
        ("Gate_B_Real_Dataset_Validation", "Gate B", "Genuine industrial dataset acquisition & validation"),
        ("Gate_C_Detection_Localization", "Gate C", "Real-data detection & localization targets"),
        ("Gate_D_Selective_Risk_Policy", "Gate D", "Independent selective-risk validation (<1% FP UB @ 95%)"),
        ("Gate_E_Inference_Latency", "Gate E", "Qualified hardware inference latency (<100 ms P95)"),
        ("Gate_F_Industrial_Pilot", "Gate F", "Physical industrial pilot completed"),
        ("Gate_G_Functional_Safety", "Gate G", "Advisory-only functional safety boundary"),
    ]
    for key, short_name, req in rows:
        g = gates.get(key, {"status": "NOT_RUN", "evidence": "Not recorded."})
        lines.append(f"| **{short_name}** | {req} | `{g['status']}` | {g['evidence']} |")
    if source_label:
        lines.append("")
        lines.append(f"_Generated by `vista_vlm.evaluation.reporting` v{REPORTING_PIPELINE_VERSION} | Source: `{source_label}`_")
    return "\n".join(lines)


def load_and_audit_artifact(
    json_path: str,
    *,
    require_real: bool = False,
    require_pretrained: bool = False,
    n_bootstraps: int = 1000,
) -> Dict[str, Any]:
    """Loads a raw experiment JSON, validates it strictly, and recomputes all aggregates."""
    with open(json_path, "r", encoding="utf-8") as f:
        artifact = json.load(f)

    valid, errors = validate_experiment_artifact(
        artifact, require_real=require_real, require_pretrained=require_pretrained
    )
    if not valid:
        raise ValueError(f"Artifact validation failed for '{json_path}': " + " | ".join(errors))

    per_cat = artifact["tracks"]["track_1_in_domain"]["per_category"]
    recomputed = recompute_macro_and_stats(per_cat, n_bootstraps=n_bootstraps)
    return {
        "source_path": json_path,
        "report_generator_version": REPORTING_PIPELINE_VERSION,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "validation_passed": valid,
        "validation_errors": errors,
        "metadata": artifact["metadata"],
        "per_category": per_cat,
        "recomputed": recomputed,
        "raw_gates": artifact.get("gates", {}),
        "selective_policies_summary": artifact.get("selective_policies_summary", {}),
    }


def update_readme_gates_block(readme_path: str, gates: Dict[str, Dict[str, Any]], source_label: str) -> bool:
    """Updates the auto-generated release gate matrix block inside README.md."""
    if not os.path.exists(readme_path):
        return False
    with open(readme_path, "r", encoding="utf-8") as f:
        content = f.read()
    block = f"{README_START_MARKER}\n{render_gate_matrix_markdown(gates, source_label=source_label)}\n{README_END_MARKER}"
    pattern = re.compile(re.escape(README_START_MARKER) + r".*?" + re.escape(README_END_MARKER), re.DOTALL)
    if not pattern.search(content):
        return False
    new_content = pattern.sub(block, content)
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(new_content)
    return True
