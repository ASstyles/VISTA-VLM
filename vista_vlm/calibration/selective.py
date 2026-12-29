"""
Selective Prediction & Industrial Safety Escalation Engine (V7.2).
=================================================================
Implements a formal 9-state fail-safe operational decision engine for industrial deployment:
  NORMAL, ANOMALY_DETECTED, UNCERTAIN, OOD, IMAGE_QUALITY_FAILURE,
  MODEL_UNAVAILABLE, CALIBRATION_INVALID, COMMUNICATION_FAILURE, HUMAN_REVIEW_REQUIRED.

V7.2 Risk-Constraint Remediation:
---------------------------------
1. Enforces `target_risk` (false-pass / defect-escape constraint) and optional
   `max_false_alarm_rate` strictly during candidate policy selection.
2. NEVER silently relaxes `min_coverage` or `target_risk`. If no candidate satisfies
   all configured constraints, returns `NO_VALID_OPERATING_POINT` and routes all
   observations to `HUMAN_REVIEW_REQUIRED` / `HUMAN_REVIEW`.
3. Separates all statistical denominators explicitly:
   - false_pass_rate        = false_passes / defective_accepted
   - defect_escape_rate     = false_passes / total_defective
   - false_alarm_rate       = false_alarms / normal_accepted
   - selective_risk         = (false_passes + false_alarms) / accepted_samples
   - autonomous_coverage    = accepted_samples / total_samples
   - abstention_rate        = (total_samples - accepted_samples) / total_samples
   - human_escalation_rate  = abstention_rate (for score-band escalation)
4. Computes Wilson score intervals (for arbitrary confidence in (0, 1)) and exact
   one-sided Clopper-Pearson binomial upper confidence bounds.
5. Supports independent policy-risk auditing (`audit_policy`) and SHA-256 verified
   policy serialization/reload (`save_policy` / `load_policy`).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.stats import beta, norm

from vista_vlm.utils.logger import setup_logger

logger = setup_logger("vista_vlm.selective")


class OperationalState(str, Enum):
    NORMAL = "NORMAL"
    ANOMALY_DETECTED = "ANOMALY_DETECTED"
    UNCERTAIN = "UNCERTAIN"
    OOD = "OOD"
    IMAGE_QUALITY_FAILURE = "IMAGE_QUALITY_FAILURE"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    CALIBRATION_INVALID = "CALIBRATION_INVALID"
    COMMUNICATION_FAILURE = "COMMUNICATION_FAILURE"
    HUMAN_REVIEW_REQUIRED = "HUMAN_REVIEW_REQUIRED"


class PhysicalDisposition(str, Enum):
    ACCEPT = "ACCEPT"
    REJECT = "REJECT"
    HOLD = "HOLD"
    QUARANTINE = "QUARANTINE"
    HUMAN_REVIEW = "HUMAN_REVIEW"


class PolicyStatus(str, Enum):
    VALID_OPERATING_POINT = "VALID_OPERATING_POINT"
    VALID_EMPIRICAL_UNBOUNDED = "VALID_EMPIRICAL_UNBOUNDED"
    NO_VALID_OPERATING_POINT = "NO_VALID_OPERATING_POINT"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
    UNINITIALIZED = "UNINITIALIZED"


def wilson_score_interval(
    successes: int,
    trials: int,
    confidence: float = 0.95
) -> Tuple[float, float]:
    """
    Computes two-sided Wilson Score confidence interval for a binomial proportion.
    Supports any confidence strictly in (0, 1).
    """
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be strictly in (0, 1), got {confidence}")
    if trials < 0 or successes < 0 or successes > trials:
        raise ValueError(f"Invalid binomial counts: successes={successes}, trials={trials}")
    if trials == 0:
        return 0.0, 1.0

    z = float(norm.ppf(0.5 + 0.5 * confidence))
    p = successes / trials
    denom = 1.0 + (z ** 2) / trials
    center = (p + (z ** 2) / (2.0 * trials)) / denom
    margin = (z / denom) * math.sqrt((p * (1.0 - p)) / trials + (z ** 2) / (4.0 * (trials ** 2)))

    lower = 0.0 if successes == 0 else max(0.0, center - margin)
    if lower < 1e-12:
        lower = 0.0
    upper = 1.0 if successes == trials else min(1.0, center + margin)
    return float(lower), float(upper)


def exact_binomial_upper_bound(
    successes: int,
    trials: int,
    confidence: float = 0.95
) -> float:
    """
    Computes exact Clopper-Pearson one-sided upper confidence bound for a failure rate.
    Uses Beta distribution quantiles. For 0 observed failures at 95% confidence:
      UB = 1 - (1 - 0.95)^(1/n)
    Reaches < 0.01 only when n >= 299.
    """
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be strictly in (0, 1), got {confidence}")
    if trials < 0 or successes < 0 or successes > trials:
        raise ValueError(f"Invalid binomial counts: successes={successes}, trials={trials}")
    if trials == 0:
        return 1.0
    if successes == trials:
        return 1.0
    upper = float(beta.ppf(confidence, successes + 1, trials - successes))
    return min(1.0, max(0.0, upper))


def minimum_zero_failure_samples(target_risk: float, confidence: float = 0.95) -> int:
    """
    Returns minimum independent trials with 0 failures required for the one-sided
    Clopper-Pearson upper confidence bound to be <= target_risk.
    """
    if not (0.0 < target_risk < 1.0):
        raise ValueError(f"target_risk must be strictly in (0, 1), got {target_risk}")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be strictly in (0, 1), got {confidence}")
    return int(math.ceil(math.log(1.0 - confidence) / math.log(1.0 - target_risk)))


def _validate_scores_labels(
    scores: Union[np.ndarray, List[float]],
    labels: Union[np.ndarray, List[int]],
    calibrated_threshold: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly validates score/label arrays and decision threshold."""
    scores_arr = np.asarray(scores, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.float64)

    if scores_arr.ndim != 1 or labels_arr.ndim != 1:
        raise ValueError(
            f"scores and labels must be 1D arrays, got shapes {scores_arr.shape} and {labels_arr.shape}"
        )
    if len(scores_arr) != len(labels_arr):
        raise ValueError(f"Length mismatch: {len(scores_arr)} scores vs {len(labels_arr)} labels")
    if not np.all(np.isfinite(scores_arr)):
        raise ValueError("Non-finite values (NaN/Inf) detected in scores.")
    if not np.all(np.isfinite(labels_arr)):
        raise ValueError("Non-finite values (NaN/Inf) detected in labels.")
    if not math.isfinite(calibrated_threshold) or calibrated_threshold < 0.0:
        raise ValueError(f"Invalid calibrated_threshold: {calibrated_threshold}. Must be finite and >= 0.")

    labels_int = labels_arr.astype(int)
    if not np.all(np.isin(labels_int, [0, 1])):
        raise ValueError(f"Labels must be binary {{0, 1}}, got unique values {np.unique(labels_arr)}")

    return scores_arr, labels_int


def _compute_band_metrics(
    scores_arr: np.ndarray,
    labels_arr: np.ndarray,
    calibrated_threshold: float,
    delta: float,
    confidence: float = 0.95
) -> Dict[str, Any]:
    """
    Computes exact selective prediction statistics for band [tau - delta, tau + delta]
    with unambiguous denominators.
    """
    low_b = max(0.0, calibrated_threshold - delta)
    high_b = min(1.0, calibrated_threshold + delta)

    n_total = len(scores_arr)
    total_defective = int(np.sum(labels_arr == 1))
    total_normal = int(np.sum(labels_arr == 0))

    # Autonomous decisions strictly outside the uncertainty band
    accepted = (scores_arr < low_b) | (scores_arr > high_b)
    n_accepted = int(np.sum(accepted))
    n_abstained = n_total - n_accepted

    coverage = float(n_accepted / max(1, n_total)) if n_total > 0 else 0.0
    abstention_rate = float(1.0 - coverage) if n_total > 0 else 1.0

    acc_scores = scores_arr[accepted]
    acc_labels = labels_arr[accepted]

    defective_mask = (acc_labels == 1)
    normal_mask = (acc_labels == 0)
    n_def_acc = int(np.sum(defective_mask))
    n_norm_acc = int(np.sum(normal_mask))

    # False pass (defect escape): true defective (1) autonomously accepted as NORMAL (score < low_b)
    false_passes = int(np.sum((acc_scores <= calibrated_threshold) & defective_mask))
    # False alarm (overkill): true normal (0) autonomously rejected as ANOMALY (score > high_b)
    false_alarms = int(np.sum((acc_scores > calibrated_threshold) & normal_mask))
    total_errors = false_passes + false_alarms

    # Distinct, explicitly defined rates:
    false_pass_rate = float(false_passes / n_def_acc) if n_def_acc > 0 else None
    defect_escape_rate_all = float(false_passes / total_defective) if total_defective > 0 else None
    false_alarm_rate = float(false_alarms / n_norm_acc) if n_norm_acc > 0 else None
    selective_risk = float(total_errors / n_accepted) if n_accepted > 0 else None

    # Binomial confidence intervals using the exact relevant denominator
    fp_ci_low, fp_ci_high = wilson_score_interval(false_passes, n_def_acc, confidence=confidence)
    fp_exact_ub = exact_binomial_upper_bound(false_passes, n_def_acc, confidence=confidence)

    fa_ci_low, fa_ci_high = wilson_score_interval(false_alarms, n_norm_acc, confidence=confidence)
    fa_exact_ub = exact_binomial_upper_bound(false_alarms, n_norm_acc, confidence=confidence)

    sr_ci_low, sr_ci_high = wilson_score_interval(total_errors, n_accepted, confidence=confidence)
    sr_exact_ub = exact_binomial_upper_bound(total_errors, n_accepted, confidence=confidence)

    return {
        "delta": float(delta),
        "lower_bound": float(low_b),
        "upper_bound": float(high_b),
        "total_samples": n_total,
        "total_defective": total_defective,
        "total_normal": total_normal,
        "accepted_samples": n_accepted,
        "abstained_samples": n_abstained,
        "coverage": coverage,
        "abstention_rate": abstention_rate,
        "human_escalation_rate": abstention_rate,
        "defective_accepted": n_def_acc,
        "normal_accepted": n_norm_acc,
        "false_passes": false_passes,
        "false_alarms": false_alarms,
        "total_errors": total_errors,
        "false_pass_rate": false_pass_rate,
        "defect_escape_rate_of_all_defects": defect_escape_rate_all,
        "false_alarm_rate": false_alarm_rate,
        "selective_risk": selective_risk,
        "false_pass_ci": [fp_ci_low, fp_ci_high],
        "false_pass_exact_upper_bound": fp_exact_ub,
        "false_alarm_ci": [fa_ci_low, fa_ci_high],
        "false_alarm_exact_upper_bound": fa_exact_ub,
        "selective_risk_ci": [sr_ci_low, sr_ci_high],
        "selective_risk_exact_upper_bound": sr_exact_ub,
    }


def _policy_digest(payload: Dict[str, Any]) -> str:
    """Computes deterministic SHA-256 checksum over policy content (excluding checksum field)."""
    clean = {k: v for k, v in payload.items() if k != "sha256"}
    raw = json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class SelectivePredictor:
    """
    Selective Prediction & Industrial Escalation Engine (V7.2).
    Enforces strict risk and coverage constraints without silent relaxation,
    supports exact one-sided Clopper-Pearson upper confidence bound gating,
    and maintains fail-closed operational semantics.
    """
    def __init__(
        self,
        uncertainty_band_width: float = 0.02,
        enabled: bool = True,
        confidence_level: float = 0.95
    ):
        if not math.isfinite(uncertainty_band_width) or uncertainty_band_width < 0.0:
            raise ValueError(f"uncertainty_band_width must be finite and >= 0, got {uncertainty_band_width}")
        if not (0.0 < confidence_level < 1.0):
            raise ValueError(f"confidence_level must be strictly in (0, 1), got {confidence_level}")

        self.uncertainty_band: Optional[float] = float(uncertainty_band_width)
        self.enabled = bool(enabled)
        self.confidence_level = float(confidence_level)
        self.policy_status: PolicyStatus = PolicyStatus.UNINITIALIZED
        self.autonomous_qualified: bool = False
        self.rejection_reason: Optional[str] = None
        self.last_policy: Optional[Dict[str, Any]] = None

    def optimize_operating_point(
        self,
        scores: Union[np.ndarray, List[float]],
        labels: Union[np.ndarray, List[int]],
        calibrated_threshold: float,
        target_risk: float = 0.01,
        max_false_alarm_rate: Optional[float] = None,
        min_coverage: float = 0.50,
        confidence: Optional[float] = None,
        enforce_upper_bound: bool = True,
        num_candidates: int = 200,
        max_delta_cap: float = 0.50,
        min_defective_accepted: int = 1,
        category: str = "default",
        provenance: str = "unspecified",
        bonferroni_correction: bool = False,
    ) -> Dict[str, Any]:
        """
        Constrained operating-point optimizer over uncertainty band width delta.

        Explicitly enforces ALL configured constraints:
          - autonomous coverage >= min_coverage
          - defective_accepted >= min_defective_accepted
          - false_pass_risk <= target_risk (using exact one-sided Clopper-Pearson upper bound
            if enforce_upper_bound=True, else observed false-pass rate with explicit flag)
          - false_alarm_risk <= max_false_alarm_rate (when specified)

        NEVER silently relaxes min_coverage or target_risk. If no candidate is feasible,
        returns status = NO_VALID_OPERATING_POINT, disables autonomous decisions, and
        records why no valid operating point existed.
        """
        if not (0.0 <= target_risk < 1.0):
            raise ValueError(f"target_risk must be in [0, 1), got {target_risk}")
        if max_false_alarm_rate is not None and not (0.0 <= max_false_alarm_rate < 1.0):
            raise ValueError(f"max_false_alarm_rate must be in [0, 1), got {max_false_alarm_rate}")
        if not (0.0 < min_coverage <= 1.0):
            raise ValueError(f"min_coverage must be in (0, 1], got {min_coverage}")
        if num_candidates < 1:
            raise ValueError(f"num_candidates must be >= 1, got {num_candidates}")
        if not math.isfinite(max_delta_cap) or max_delta_cap <= 0.0:
            raise ValueError(f"max_delta_cap must be finite and > 0, got {max_delta_cap}")

        conf = self.confidence_level if confidence is None else float(confidence)
        if not (0.0 < conf < 1.0):
            raise ValueError(f"confidence must be strictly in (0, 1), got {conf}")

        scores_arr, labels_arr = _validate_scores_labels(scores, labels, calibrated_threshold)
        n_total = len(scores_arr)
        total_def = int(np.sum(labels_arr == 1))
        total_norm = int(np.sum(labels_arr == 0))

        # Effective confidence level if Bonferroni simultaneous bound correction requested
        alpha_eff = (1.0 - conf) / max(1, num_candidates) if bonferroni_correction else (1.0 - conf)
        conf_eff = 1.0 - alpha_eff

        min_req_zero_fail = minimum_zero_failure_samples(max(target_risk, 1e-6), conf) if target_risk > 0 else None

        base_policy: Dict[str, Any] = {
            "version": "7.2.0",
            "category": category,
            "provenance": provenance,
            "calibrated_threshold": round(float(calibrated_threshold), 6),
            "target_risk": float(target_risk),
            "max_false_alarm_rate": float(max_false_alarm_rate) if max_false_alarm_rate is not None else None,
            "min_coverage": float(min_coverage),
            "confidence_level": float(conf),
            "effective_confidence_level": round(float(conf_eff), 6),
            "bonferroni_correction": bool(bonferroni_correction),
            "enforce_upper_bound": bool(enforce_upper_bound),
            "min_defective_accepted": int(min_defective_accepted),
            "tuning_total_samples": n_total,
            "tuning_total_defective": total_def,
            "tuning_total_normal": total_norm,
            "min_zero_failure_defects_for_bound": min_req_zero_fail,
            "num_candidates_evaluated": 0,
            "num_feasible_candidates": 0,
            "requires_independent_risk_audit": True,
            "audit_status": "UNAUDITED",
        }

        if n_total == 0 or total_def == 0 or total_norm == 0:
            reason = (
                f"Insufficient or single-class tuning data (N={n_total}, normal={total_norm}, defective={total_def}). "
                "Both normal (0) and defective (1) observations are required to optimize selective risk."
            )
            self.uncertainty_band = None
            self.policy_status = PolicyStatus.INSUFFICIENT_DATA
            self.autonomous_qualified = False
            self.rejection_reason = reason
            policy = {
                **base_policy,
                "status": PolicyStatus.INSUFFICIENT_DATA.value,
                "selected_delta": None,
                "autonomous_qualified": False,
                "reason": reason,
                "selection_metrics": None,
                "best_observed_candidate": None,
            }
            policy["sha256"] = _policy_digest(policy)
            self.last_policy = policy
            logger.warning(f"SelectivePredictor [{category}]: {reason}")
            return policy

        # Candidate deltas span from 0.0 (no abstention) up to distance covering threshold margins
        max_dist = float(np.max(np.abs(scores_arr - calibrated_threshold)))
        upper_delta = min(float(max_delta_cap), max(1e-4, max_dist + 1e-4))
        candidate_deltas = np.linspace(0.0, upper_delta, num_candidates)

        feasible: List[Dict[str, Any]] = []
        best_observed: Optional[Dict[str, Any]] = None
        fail_counts = {
            "coverage_below_min": 0,
            "defective_accepted_below_min": 0,
            "false_pass_risk_exceeded": 0,
            "false_alarm_risk_exceeded": 0,
        }

        for delta in candidate_deltas:
            m = _compute_band_metrics(scores_arr, labels_arr, calibrated_threshold, float(delta), confidence=conf_eff)
            if best_observed is None or (
                (m["false_passes"], m["false_alarms"], -m["coverage"], m["delta"])
                < (best_observed["false_passes"], best_observed["false_alarms"], -best_observed["coverage"], best_observed["delta"])
            ):
                best_observed = m

            if m["coverage"] + 1e-12 < min_coverage:
                fail_counts["coverage_below_min"] += 1
                continue
            if m["defective_accepted"] < min_defective_accepted:
                fail_counts["defective_accepted_below_min"] += 1
                continue

            fp_metric = m["false_pass_exact_upper_bound"] if enforce_upper_bound else m["false_pass_rate"]
            if fp_metric is None or fp_metric > target_risk + 1e-12:
                fail_counts["false_pass_risk_exceeded"] += 1
                continue

            if max_false_alarm_rate is not None:
                fa_metric = m["false_alarm_exact_upper_bound"] if enforce_upper_bound else m["false_alarm_rate"]
                if fa_metric is None or fa_metric > max_false_alarm_rate + 1e-12:
                    fail_counts["false_alarm_risk_exceeded"] += 1
                    continue

            feasible.append(m)

        base_policy["num_candidates_evaluated"] = len(candidate_deltas)
        base_policy["num_feasible_candidates"] = len(feasible)
        base_policy["constraint_failure_counts"] = fail_counts

        if not feasible:
            if enforce_upper_bound and total_def < (min_req_zero_fail or 0):
                bound_detail = (
                    f"Exact one-sided {conf:.0%} Clopper-Pearson upper bound cannot fall <= {target_risk:.2%} "
                    f"with only N_def={total_def} tuning defects (minimum {min_req_zero_fail} zero-failure "
                    f"accepted defects required)."
                )
            else:
                bound_detail = (
                    f"No candidate uncertainty band in [0.0, {upper_delta:.4f}] satisfied "
                    f"target_risk <= {target_risk:.2%}, min_coverage >= {min_coverage:.2%}"
                    + (f", max_false_alarm_rate <= {max_false_alarm_rate:.2%}" if max_false_alarm_rate is not None else "")
                    + f" (failure counts: {fail_counts})."
                )
            reason = f"NO_VALID_OPERATING_POINT: {bound_detail} Autonomous operation unqualified; routing to HUMAN_REVIEW."
            self.uncertainty_band = None
            self.policy_status = PolicyStatus.NO_VALID_OPERATING_POINT
            self.autonomous_qualified = False
            self.rejection_reason = reason
            policy = {
                **base_policy,
                "status": PolicyStatus.NO_VALID_OPERATING_POINT.value,
                "selected_delta": None,
                "autonomous_qualified": False,
                "reason": reason,
                "selection_metrics": None,
                "best_observed_candidate": _round_metrics(best_observed),
            }
            policy["sha256"] = _policy_digest(policy)
            self.last_policy = policy
            logger.warning(f"SelectivePredictor [{category}]: {reason}")
            return policy

        # Among feasible policies meeting ALL constraints:
        # 1. Maximize autonomous coverage
        # 2. Minimize false passes, then false alarms
        # 3. Prefer smallest uncertainty band delta
        best = max(
            feasible,
            key=lambda c: (round(c["coverage"], 6), -c["false_passes"], -c["false_alarms"], -c["delta"])
        )
        selected_delta = round(float(best["delta"]), 6)
        status = (
            PolicyStatus.VALID_OPERATING_POINT
            if enforce_upper_bound
            else PolicyStatus.VALID_EMPIRICAL_UNBOUNDED
        )
        self.uncertainty_band = selected_delta
        self.policy_status = status
        # Never mark autonomous_qualified True before independent risk audit unless bound enforced
        self.autonomous_qualified = bool(enforce_upper_bound)
        self.rejection_reason = None

        reason = (
            f"Feasible operating point selected: delta={selected_delta:.4f}, "
            f"coverage={best['coverage']:.2%}, "
            f"observed_fp_rate={best['false_pass_rate']:.2%}, "
            f"exact_ub_{int(round(conf*100))}={best['false_pass_exact_upper_bound']:.2%}."
        )
        if not enforce_upper_bound:
            reason += " NOTE: Selected on observed risk only (enforce_upper_bound=False); exact upper bound NOT satisfied unless audited."

        policy = {
            **base_policy,
            "status": status.value,
            "selected_delta": selected_delta,
            "autonomous_qualified": self.autonomous_qualified,
            "reason": reason,
            "selection_metrics": _round_metrics(best),
            "best_observed_candidate": _round_metrics(best),
        }
        policy["sha256"] = _policy_digest(policy)
        self.last_policy = policy
        logger.info(f"SelectivePredictor [{category}]: {reason}")
        return policy

    def calibrate_uncertainty_band(
        self,
        scores: Union[np.ndarray, List[float]],
        labels: Union[np.ndarray, List[int]],
        calibrated_threshold: float,
        target_risk: float = 0.01,
        min_coverage: float = 0.50,
        max_false_alarm_rate: Optional[float] = None,
        enforce_upper_bound: bool = False,
        confidence: Optional[float] = None,
    ) -> Optional[float]:
        """
        Backward-compatible wrapper around `optimize_operating_point`.
        Returns the selected uncertainty band delta if feasible, or None if
        NO_VALID_OPERATING_POINT / INSUFFICIENT_DATA.

        IMPORTANT: Unlike V7.1, `target_risk` strictly filters candidate policies and
        `min_coverage` is NEVER silently relaxed.
        """
        policy = self.optimize_operating_point(
            scores=scores,
            labels=labels,
            calibrated_threshold=calibrated_threshold,
            target_risk=target_risk,
            max_false_alarm_rate=max_false_alarm_rate,
            min_coverage=min_coverage,
            confidence=confidence,
            enforce_upper_bound=enforce_upper_bound,
        )
        return policy["selected_delta"]

    def audit_policy(
        self,
        scores: Union[np.ndarray, List[float]],
        labels: Union[np.ndarray, List[int]],
        calibrated_threshold: Optional[float] = None,
        uncertainty_band: Optional[float] = None,
        target_risk: Optional[float] = None,
        max_false_alarm_rate: Optional[float] = None,
        min_coverage: Optional[float] = None,
        confidence: Optional[float] = None,
        provenance: str = "unspecified",
    ) -> Dict[str, Any]:
        """
        Independently audits a previously selected operating policy on a held-out
        risk-audit partition (strictly disjoint from tuning data).
        """
        pol = self.last_policy or {}
        tau = float(pol["calibrated_threshold"]) if calibrated_threshold is None else float(calibrated_threshold)
        delta = self.uncertainty_band if uncertainty_band is None else float(uncertainty_band)
        t_risk = float(pol.get("target_risk", 0.01)) if target_risk is None else float(target_risk)
        m_fa = pol.get("max_false_alarm_rate") if max_false_alarm_rate is None else max_false_alarm_rate
        min_cov = float(pol.get("min_coverage", 0.50)) if min_coverage is None else float(min_coverage)
        conf = self.confidence_level if confidence is None else float(confidence)

        scores_arr, labels_arr = _validate_scores_labels(scores, labels, tau)
        is_synthetic = "synthetic" in provenance.lower()

        if delta is None:
            return {
                "audit_status": "UNQUALIFIED_NO_VALID_OPERATING_POINT",
                "passes_observed_risk": False,
                "passes_upper_bound_risk": False,
                "passes_coverage": False,
                "passes_independent_audit": False,
                "provenance": provenance,
                "is_synthetic": is_synthetic,
                "reason": self.rejection_reason or "No valid operating point was selected during tuning.",
                "metrics": None,
            }

        m = _compute_band_metrics(scores_arr, labels_arr, tau, delta, confidence=conf)
        fp_obs_ok = (m["false_pass_rate"] is not None) and (m["false_pass_rate"] <= t_risk + 1e-12)
        fp_ub_ok = (m["defective_accepted"] > 0) and (m["false_pass_exact_upper_bound"] <= t_risk + 1e-12)
        cov_ok = m["coverage"] + 1e-12 >= min_cov
        fa_ok = True
        if m_fa is not None:
            fa_ok = (m["false_alarm_rate"] is not None) and (m["false_alarm_rate"] <= m_fa + 1e-12)

        if is_synthetic:
            status = "SYNTHETIC_AUDIT_ONLY_NOT_INDUSTRIAL_CERTIFICATION"
            passes_indep = False
        elif not cov_ok:
            status = "AUDIT_FAILED_COVERAGE_BELOW_MIN"
            passes_indep = False
        elif not fp_obs_ok:
            status = "AUDIT_FAILED_FALSE_PASS_RISK_EXCEEDED"
            passes_indep = False
        elif not fa_ok:
            status = "AUDIT_FAILED_FALSE_ALARM_RISK_EXCEEDED"
            passes_indep = False
        elif not fp_ub_ok:
            status = "AUDIT_INSUFFICIENT_SAMPLE_SIZE_FOR_UPPER_BOUND"
            passes_indep = False
        else:
            status = "AUDIT_PASSED_STATISTICALLY_CERTIFIED"
            passes_indep = True

        return {
            "audit_status": status,
            "target_risk": t_risk,
            "max_false_alarm_rate": m_fa,
            "min_coverage": min_cov,
            "confidence_level": conf,
            "passes_observed_risk": bool(fp_obs_ok),
            "passes_upper_bound_risk": bool(fp_ub_ok),
            "passes_coverage": bool(cov_ok),
            "passes_false_alarm_limit": bool(fa_ok),
            "passes_independent_audit": bool(passes_indep),
            "provenance": provenance,
            "is_synthetic": is_synthetic,
            "metrics": _round_metrics(m),
        }

    def evaluate_false_pass_risk(
        self,
        scores: Union[np.ndarray, List[float]],
        labels: Union[np.ndarray, List[int]],
        calibrated_threshold: float,
        uncertainty_band: Optional[float] = None,
        provenance: str = "synthetic",
        confidence: Optional[float] = None,
        target_risk: float = 0.01,
    ) -> Dict[str, Any]:
        """
        Rigorously evaluates false-pass (defect escape) and false-alarm (overkill) risks
        with Wilson score confidence intervals and exact one-sided Clopper-Pearson upper bound.
        Explicitly handles NO_VALID_OPERATING_POINT (full abstention).
        """
        scores_arr, labels_arr = _validate_scores_labels(scores, labels, calibrated_threshold)
        conf = self.confidence_level if confidence is None else float(confidence)
        if not (0.0 < conf < 1.0):
            raise ValueError(f"confidence must be strictly in (0, 1), got {conf}")

        is_synthetic = "synthetic" in provenance.lower()
        effective_band = self.uncertainty_band if uncertainty_band is None else uncertainty_band

        if effective_band is None:
            # Fail-closed: no valid operating point -> 100% abstention
            n_total = len(scores_arr)
            min_req = minimum_zero_failure_samples(max(target_risk, 1e-6), conf) if target_risk > 0 else 299
            return {
                "policy_status": self.policy_status.value,
                "total_samples": n_total,
                "accepted_samples": 0,
                "abstained_samples": n_total,
                "coverage": 0.0,
                "abstention_rate": 1.0,
                "human_escalation_rate": 1.0,
                "total_defective": int(np.sum(labels_arr == 1)),
                "defective_accepted": 0,
                "false_passes": 0,
                "observed_false_pass_rate": None,
                "defect_escape_rate_of_all_defects": 0.0 if int(np.sum(labels_arr == 1)) > 0 else None,
                "false_pass_ci_95": [0.0, 1.0],
                "false_pass_exact_upper_bound_95": 1.0,
                "total_normal": int(np.sum(labels_arr == 0)),
                "normal_accepted": 0,
                "false_alarms": 0,
                "observed_false_alarm_rate": None,
                "false_alarm_ci_95": [0.0, 1.0],
                "selective_risk": None,
                "provenance": provenance,
                "is_synthetic": is_synthetic,
                "is_sample_size_sufficient_for_1pct": False,
                "min_zero_failure_defects_required": min_req,
                "guarantee_status": "NO_VALID_OPERATING_POINT_ALL_ROUTED_TO_HUMAN_REVIEW",
                "sample_size_note": self.rejection_reason or "All observations routed to HUMAN_REVIEW because no valid policy exists."
            }

        band = float(effective_band)
        if not math.isfinite(band) or band < 0.0:
            raise ValueError(f"uncertainty_band must be finite and >= 0, got {band}")

        m = _compute_band_metrics(scores_arr, labels_arr, calibrated_threshold, band, confidence=conf)
        n_defective = m["defective_accepted"]
        exact_ub = m["false_pass_exact_upper_bound"]
        min_req = minimum_zero_failure_samples(max(target_risk, 1e-6), conf) if target_risk > 0 else 299
        is_sample_size_sufficient = bool(n_defective >= min_req)

        if is_synthetic:
            guarantee_status = "SYNTHETIC_DEVELOPMENTAL_EVIDENCE_ONLY_NO_PRODUCTION_ESCAPE_GUARANTEE"
            sample_note = (
                f"Evaluation on {provenance} data (N_def_accepted={n_defective}, min_req={min_req} for "
                f"{conf:.0%} bound <= {target_risk:.2%}). Synthetic risk CANNOT certify production escape rates."
            )
        elif n_defective == 0:
            guarantee_status = "NO_ACCEPTED_DEFECTIVE_SAMPLES"
            sample_note = "Zero defective observations were autonomously accepted; false-pass rate is undefined (upper bound = 100%)."
        elif exact_ub <= target_risk:
            guarantee_status = "STATISTICALLY_SUPPORTED_UPPER_BOUND"
            sample_note = (
                f"Sufficient accepted defect samples (N_def_accepted={n_defective}); "
                f"exact {conf:.0%} upper bound is {exact_ub:.2%} <= {target_risk:.2%}."
            )
        elif is_sample_size_sufficient:
            guarantee_status = "UPPER_BOUND_EXCEEDS_TARGET_RISK"
            sample_note = (
                f"Observed false passes produce exact {conf:.0%} upper bound {exact_ub:.2%} > target {target_risk:.2%}."
            )
        else:
            guarantee_status = "SAMPLE_SIZE_LIMITED_ESTIMATE"
            sample_note = (
                f"Accepted defective sample size (N_def_accepted={n_defective} < {min_req}) is insufficient "
                f"to certify {target_risk:.2%} at {conf:.0%} confidence; exact upper bound is {exact_ub:.2%}."
            )

        return {
            "policy_status": self.policy_status.value,
            "total_samples": m["total_samples"],
            "accepted_samples": m["accepted_samples"],
            "abstained_samples": m["abstained_samples"],
            "coverage": round(m["coverage"], 4),
            "abstention_rate": round(m["abstention_rate"], 4),
            "human_escalation_rate": round(m["human_escalation_rate"], 4),
            "total_defective": m["total_defective"],
            "defective_accepted": n_defective,
            "false_passes": m["false_passes"],
            "observed_false_pass_rate": round(m["false_pass_rate"], 4) if m["false_pass_rate"] is not None else None,
            "defect_escape_rate_of_all_defects": (
                round(m["defect_escape_rate_of_all_defects"], 4)
                if m["defect_escape_rate_of_all_defects"] is not None else None
            ),
            "false_pass_ci_95": [round(m["false_pass_ci"][0], 4), round(m["false_pass_ci"][1], 4)],
            "false_pass_exact_upper_bound_95": round(exact_ub, 4),
            "total_normal": m["total_normal"],
            "normal_accepted": m["normal_accepted"],
            "false_alarms": m["false_alarms"],
            "observed_false_alarm_rate": round(m["false_alarm_rate"], 4) if m["false_alarm_rate"] is not None else None,
            "false_alarm_ci_95": [round(m["false_alarm_ci"][0], 4), round(m["false_alarm_ci"][1], 4)],
            "selective_risk": round(m["selective_risk"], 4) if m["selective_risk"] is not None else None,
            "confidence_level": conf,
            "target_risk": target_risk,
            "provenance": provenance,
            "is_synthetic": is_synthetic,
            "is_sample_size_sufficient_for_1pct": is_sample_size_sufficient,
            "min_zero_failure_defects_required": min_req,
            "guarantee_status": guarantee_status,
            "sample_size_note": sample_note
        }

    def compute_risk_coverage_curve(
        self,
        scores: Union[np.ndarray, List[float]],
        labels: Union[np.ndarray, List[int]],
        calibrated_threshold: float,
        num_steps: int = 50
    ) -> List[Dict[str, Optional[float]]]:
        """
        Computes the complete risk-coverage trade-off curve across candidate uncertainty bands.
        """
        scores_arr, labels_arr = _validate_scores_labels(scores, labels, calibrated_threshold)
        deltas = np.linspace(0.0, 0.40, num_steps)
        curve: List[Dict[str, Optional[float]]] = []

        for d in deltas:
            m = _compute_band_metrics(scores_arr, labels_arr, calibrated_threshold, float(d), confidence=self.confidence_level)
            curve.append({
                "delta": round(float(d), 4),
                "coverage": round(m["coverage"], 4),
                "selective_risk": round(m["selective_risk"], 4) if m["selective_risk"] is not None else None,
                "false_pass_rate": round(m["false_pass_rate"], 4) if m["false_pass_rate"] is not None else None,
                "false_pass_exact_upper_bound": round(m["false_pass_exact_upper_bound"], 4),
                "false_alarm_rate": round(m["false_alarm_rate"], 4) if m["false_alarm_rate"] is not None else None,
                "abstention_rate": round(m["abstention_rate"], 4),
            })
        return curve

    def save_policy(self, path: str, policy: Optional[Dict[str, Any]] = None) -> str:
        """Saves selective prediction policy atomically with SHA-256 integrity digest."""
        payload = dict(policy if policy is not None else (self.last_policy or {}))
        if not payload:
            raise ValueError("No policy available to save. Call optimize_operating_point() first.")
        payload["sha256"] = _policy_digest(payload)

        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp_path = f"{path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, path)
        return payload["sha256"]

    def load_policy(self, path: str) -> Dict[str, Any]:
        """Loads and cryptographically verifies a serialized selective policy."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Selective policy file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        stored_hash = payload.get("sha256")
        if not stored_hash:
            raise ValueError(f"Corrupt policy file {path}: missing SHA-256 integrity digest.")
        computed_hash = _policy_digest(payload)
        if computed_hash != stored_hash:
            raise ValueError(
                f"CRITICAL POLICY TAMPERING/CORRUPTION DETECTED in {path}: "
                f"expected SHA-256 {stored_hash}, computed {computed_hash}."
            )

        status_str = payload.get("status", PolicyStatus.NO_VALID_OPERATING_POINT.value)
        self.policy_status = PolicyStatus(status_str)
        delta = payload.get("selected_delta")
        self.uncertainty_band = float(delta) if delta is not None else None
        self.confidence_level = float(payload.get("confidence_level", self.confidence_level))
        self.autonomous_qualified = bool(payload.get("autonomous_qualified", False))
        self.rejection_reason = payload.get("reason") if self.uncertainty_band is None else None
        self.last_policy = payload
        return payload

    def evaluate_decision(
        self,
        anomaly_score: float,
        calibrated_threshold: Optional[float],
        is_ood: bool,
        is_calibrated: bool = True,
        image_quality_ok: bool = True,
        model_ready: bool = True,
        is_region_ambiguous: bool = False
    ) -> Dict[str, Any]:
        """
        Evaluates the deterministic 9-state fail-safe operational decision engine.
        Ensures fail-closed disposition: under any uncalibrated, OOD, invalid-policy,
        non-finite, or uncertain state, physical disposition is NEVER ACCEPT.
        """
        if not model_ready:
            return {
                "state": OperationalState.MODEL_UNAVAILABLE.value,
                "disposition": PhysicalDisposition.QUARANTINE.value,
                "human_review_required": True,
                "reason": "Model weights, memory bank, or inference dependencies are unavailable.",
                "in_uncertainty_band": False
            }

        if not image_quality_ok:
            return {
                "state": OperationalState.IMAGE_QUALITY_FAILURE.value,
                "disposition": PhysicalDisposition.HOLD.value,
                "human_review_required": True,
                "reason": "Image failed acquisition quality validation (blur, underexposure, or dimension violation).",
                "in_uncertainty_band": False
            }

        if not is_calibrated or calibrated_threshold is None:
            return {
                "state": OperationalState.CALIBRATION_INVALID.value,
                "disposition": PhysicalDisposition.HUMAN_REVIEW.value,
                "human_review_required": True,
                "reason": "Category has no split conformal calibration profile. Autonomous decisions disabled.",
                "in_uncertainty_band": False
            }

        if not math.isfinite(anomaly_score) or not math.isfinite(calibrated_threshold):
            return {
                "state": OperationalState.CALIBRATION_INVALID.value,
                "disposition": PhysicalDisposition.QUARANTINE.value,
                "human_review_required": True,
                "reason": "Non-finite anomaly score or calibrated threshold detected.",
                "in_uncertainty_band": False
            }

        if is_ood:
            return {
                "state": OperationalState.OOD.value,
                "disposition": PhysicalDisposition.QUARANTINE.value,
                "human_review_required": True,
                "reason": "Inspection sample detected as Out-of-Distribution (unseen class or severe domain shift).",
                "in_uncertainty_band": False
            }

        # Fail closed if policy optimization explicitly found NO_VALID_OPERATING_POINT
        if self.uncertainty_band is None or self.policy_status in (
            PolicyStatus.NO_VALID_OPERATING_POINT,
            PolicyStatus.INSUFFICIENT_DATA,
        ):
            return {
                "state": OperationalState.HUMAN_REVIEW_REQUIRED.value,
                "disposition": PhysicalDisposition.HUMAN_REVIEW.value,
                "human_review_required": True,
                "reason": self.rejection_reason or "No valid selective operating point configured; autonomous decisions disabled.",
                "in_uncertainty_band": True
            }

        # Check uncertainty band around calibrated threshold
        low_bound = max(0.0, calibrated_threshold - self.uncertainty_band)
        high_bound = min(1.0, calibrated_threshold + self.uncertainty_band)
        in_band = bool(self.enabled and (low_bound <= anomaly_score <= high_bound))

        if in_band:
            return {
                "state": OperationalState.UNCERTAIN.value,
                "disposition": PhysicalDisposition.HUMAN_REVIEW.value,
                "human_review_required": True,
                "reason": f"Anomaly score {anomaly_score:.4f} is within uncertainty band [{low_bound:.4f}, {high_bound:.4f}].",
                "in_uncertainty_band": True
            }

        if is_region_ambiguous:
            return {
                "state": OperationalState.HUMAN_REVIEW_REQUIRED.value,
                "disposition": PhysicalDisposition.HUMAN_REVIEW.value,
                "human_review_required": True,
                "reason": "Multimodal Vision-Language candidate classification has high semantic ambiguity.",
                "in_uncertainty_band": False
            }

        # Autonomous Decision
        if anomaly_score > calibrated_threshold:
            return {
                "state": OperationalState.ANOMALY_DETECTED.value,
                "disposition": PhysicalDisposition.REJECT.value,
                "human_review_required": False,
                "reason": f"Anomaly score {anomaly_score:.4f} exceeds calibrated threshold {calibrated_threshold:.4f}.",
                "in_uncertainty_band": False
            }
        else:
            return {
                "state": OperationalState.NORMAL.value,
                "disposition": PhysicalDisposition.ACCEPT.value,
                "human_review_required": False,
                "reason": f"Anomaly score {anomaly_score:.4f} is below calibrated threshold {calibrated_threshold:.4f}.",
                "in_uncertainty_band": False
            }


def _round_metrics(m: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if m is None:
        return None
    out: Dict[str, Any] = {}
    for k, v in m.items():
        if isinstance(v, float):
            out[k] = round(v, 6)
        elif isinstance(v, list):
            out[k] = [round(x, 6) if isinstance(x, float) else x for x in v]
        else:
            out[k] = v
    return out
