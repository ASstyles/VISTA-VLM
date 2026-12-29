"""
V7.2 Selective Prediction Risk-Constraint Regression Tests.
=========================================================
Validates strict enforcement of target_risk, min_coverage, Clopper-Pearson
exact bounds, fail-closed NO_VALID_OPERATING_POINT behavior, denominator
clarity, independent auditing, input validation, and SHA-256 serialization.
"""

import json
import numpy as np
import pytest

from vista_vlm.calibration.selective import (
    OperationalState,
    PhysicalDisposition,
    PolicyStatus,
    SelectivePredictor,
    exact_binomial_upper_bound,
    minimum_zero_failure_samples,
    wilson_score_interval,
)


def test_minimum_zero_failure_samples_95_1pct():
    assert minimum_zero_failure_samples(0.01, confidence=0.95) == 299
    assert exact_binomial_upper_bound(0, 298, confidence=0.95) > 0.01
    assert exact_binomial_upper_bound(0, 299, confidence=0.95) <= 0.01


def test_wilson_arbitrary_confidence_levels():
    l90, h90 = wilson_score_interval(2, 50, confidence=0.90)
    l95, h95 = wilson_score_interval(2, 50, confidence=0.95)
    l99, h99 = wilson_score_interval(2, 50, confidence=0.99)
    assert l99 <= l95 <= l90
    assert h90 <= h95 <= h99

    with pytest.raises(ValueError):
        wilson_score_interval(1, 10, confidence=1.0)
    with pytest.raises(ValueError):
        wilson_score_interval(11, 10, confidence=0.95)


def test_zero_false_passes_empirical_vs_upper_bound():
    sel = SelectivePredictor(confidence_level=0.95)
    scores = np.concatenate([np.linspace(0.05, 0.35, 30), np.linspace(0.65, 0.95, 30)])
    labels = np.array([0] * 30 + [1] * 30)

    # Empirical mode passes with 0 escapes and 100% coverage
    pol_emp = sel.optimize_operating_point(
        scores, labels, calibrated_threshold=0.50,
        target_risk=0.01, min_coverage=0.80, enforce_upper_bound=False
    )
    assert pol_emp["status"] == PolicyStatus.VALID_EMPIRICAL_UNBOUNDED.value
    assert pol_emp["selection_metrics"]["false_passes"] == 0
    assert pol_emp["selection_metrics"]["coverage"] == 1.0

    # Strict exact upper bound mode MUST reject because N_def=30 < 299!
    pol_strict = sel.optimize_operating_point(
        scores, labels, calibrated_threshold=0.50,
        target_risk=0.01, min_coverage=0.80, enforce_upper_bound=True
    )
    assert pol_strict["status"] == PolicyStatus.NO_VALID_OPERATING_POINT.value
    assert pol_strict["selected_delta"] is None
    assert pol_strict["autonomous_qualified"] is False
    assert sel.policy_status == PolicyStatus.NO_VALID_OPERATING_POINT

    # Decision engine MUST fail closed to HUMAN_REVIEW when no valid policy exists
    dec = sel.evaluate_decision(anomaly_score=0.05, calibrated_threshold=0.50, is_ood=False)
    assert dec["state"] == OperationalState.HUMAN_REVIEW_REQUIRED.value
    assert dec["disposition"] == PhysicalDisposition.HUMAN_REVIEW.value
    assert dec["human_review_required"] is True


def test_upper_bound_passes_with_sufficient_zero_failure_sample_size():
    sel = SelectivePredictor(confidence_level=0.95)
    scores = np.concatenate([np.full(320, 0.1), np.full(320, 0.9)])
    labels = np.array([0] * 320 + [1] * 320)

    pol = sel.optimize_operating_point(
        scores, labels, calibrated_threshold=0.50,
        target_risk=0.01, max_false_alarm_rate=0.01, min_coverage=0.90,
        enforce_upper_bound=True
    )
    assert pol["status"] == PolicyStatus.VALID_OPERATING_POINT.value
    assert pol["autonomous_qualified"] is True
    assert pol["selection_metrics"]["false_pass_exact_upper_bound"] <= 0.01
    assert pol["selection_metrics"]["false_alarm_exact_upper_bound"] <= 0.01


def test_multiple_false_passes_never_silently_relax_constraints():
    sel = SelectivePredictor()
    # Overlapping distributions mimicking V7.1 Cable failure case
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.42, 0.45, 0.12, 0.15, 0.18, 0.85, 0.90, 0.92])
    labels = np.array([0,   0,   0,   0,   0,    0,    1,    1,    1,    1,    1,    1])

    pol = sel.optimize_operating_point(
        scores, labels, calibrated_threshold=0.50,
        target_risk=0.01, min_coverage=0.50, enforce_upper_bound=False
    )
    assert pol["status"] == PolicyStatus.NO_VALID_OPERATING_POINT.value
    assert pol["selected_delta"] is None
    assert "NO_VALID_OPERATING_POINT" in pol["reason"]

    # evaluate_false_pass_risk must reflect full abstention (coverage=0.0)
    ev = sel.evaluate_false_pass_risk(scores, labels, calibrated_threshold=0.50, provenance="real_public_dataset")
    assert ev["accepted_samples"] == 0
    assert ev["coverage"] == 0.0
    assert ev["abstention_rate"] == 1.0
    assert ev["human_escalation_rate"] == 1.0


def test_target_risk_actually_filters_candidates():
    sel = SelectivePredictor()
    # 100 normal all below 0.4, 100 defective where 2 escape at 0.20 (2% false pass rate)
    norm_s = np.linspace(0.05, 0.35, 100)
    def_s = np.concatenate([np.array([0.20, 0.20]), np.linspace(0.65, 0.95, 98)])
    scores = np.concatenate([norm_s, def_s])
    labels = np.array([0] * 100 + [1] * 100)

    # With target_risk=0.05, 2% observed risk is allowed
    pol_loose = sel.optimize_operating_point(
        scores, labels, calibrated_threshold=0.50,
        target_risk=0.05, min_coverage=0.80, enforce_upper_bound=False
    )
    assert pol_loose["status"] == PolicyStatus.VALID_EMPIRICAL_UNBOUNDED.value

    # With target_risk=0.01, 2% observed risk MUST be rejected!
    pol_strict = sel.optimize_operating_point(
        scores, labels, calibrated_threshold=0.50,
        target_risk=0.01, min_coverage=0.80, enforce_upper_bound=False
    )
    assert pol_strict["status"] == PolicyStatus.NO_VALID_OPERATING_POINT.value


def test_zero_accepted_and_zero_accepted_defective_denominators():
    sel = SelectivePredictor(uncertainty_band_width=0.45)
    scores = np.array([0.4, 0.45, 0.55, 0.6])
    labels = np.array([0, 0, 1, 1])

    # All abstained (every score within [0.05, 0.95])
    ev_all_abstain = sel.evaluate_false_pass_risk(scores, labels, calibrated_threshold=0.50, provenance="real")
    assert ev_all_abstain["accepted_samples"] == 0
    assert ev_all_abstain["coverage"] == 0.0
    assert ev_all_abstain["observed_false_pass_rate"] is None
    assert ev_all_abstain["selective_risk"] is None
    assert ev_all_abstain["false_pass_exact_upper_bound_95"] == 1.0

    # Only normal accepted, 0 defective accepted
    scores2 = np.array([0.1, 0.12, 0.48, 0.52])
    labels2 = np.array([0, 0, 1, 1])
    ev_no_def = sel.evaluate_false_pass_risk(scores2, labels2, calibrated_threshold=0.50, uncertainty_band=0.10, provenance="real")
    assert ev_no_def["accepted_samples"] == 2
    assert ev_no_def["defective_accepted"] == 0
    assert ev_no_def["observed_false_pass_rate"] is None
    assert ev_no_def["false_pass_exact_upper_bound_95"] == 1.0
    assert ev_no_def["guarantee_status"] == "NO_ACCEPTED_DEFECTIVE_SAMPLES"


def test_all_accepted_and_distinct_denominators():
    sel = SelectivePredictor(uncertainty_band_width=0.0)
    # 2 normal, 4 defective; 1 defective accepted as normal (false pass), 1 normal rejected (false alarm)
    scores = np.array([0.2, 0.8, 0.3, 0.7, 0.8, 0.9])
    labels = np.array([0,   0,   1,   1,   1,   1])
    ev = sel.evaluate_false_pass_risk(scores, labels, calibrated_threshold=0.50, provenance="real")
    assert ev["accepted_samples"] == 6
    assert ev["false_passes"] == 1
    assert ev["false_alarms"] == 1
    assert ev["observed_false_pass_rate"] == pytest.approx(1 / 4, abs=1e-4)
    assert ev["defect_escape_rate_of_all_defects"] == pytest.approx(1 / 4, abs=1e-4)
    assert ev["observed_false_alarm_rate"] == pytest.approx(1 / 2, abs=1e-4)
    assert ev["selective_risk"] == pytest.approx(2 / 6, abs=1e-4)


def test_single_class_and_invalid_inputs():
    sel = SelectivePredictor()

    # Single-class tuning
    pol = sel.optimize_operating_point([0.1, 0.2, 0.3], [0, 0, 0], calibrated_threshold=0.5)
    assert pol["status"] == PolicyStatus.INSUFFICIENT_DATA.value
    assert pol["selected_delta"] is None

    # Non-finite scores
    with pytest.raises(ValueError, match="Non-finite"):
        sel.optimize_operating_point([0.1, float("nan"), 0.9], [0, 0, 1], calibrated_threshold=0.5)
    with pytest.raises(ValueError, match="Non-finite"):
        sel.evaluate_false_pass_risk([0.1, float("inf"), 0.9], [0, 0, 1], calibrated_threshold=0.5)

    # Negative / invalid thresholds
    with pytest.raises(ValueError, match="calibrated_threshold"):
        sel.optimize_operating_point([0.1, 0.9], [0, 1], calibrated_threshold=-0.1)
    with pytest.raises(ValueError, match="target_risk"):
        sel.optimize_operating_point([0.1, 0.9], [0, 1], calibrated_threshold=0.5, target_risk=1.5)
    with pytest.raises(ValueError, match="min_coverage"):
        sel.optimize_operating_point([0.1, 0.9], [0, 1], calibrated_threshold=0.5, min_coverage=0.0)


def test_independent_audit_and_policy_serialization_roundtrip(tmp_path):
    sel = SelectivePredictor(confidence_level=0.95)
    tune_scores = np.concatenate([np.full(20, 0.1), np.full(20, 0.9)])
    tune_labels = np.array([0] * 20 + [1] * 20)
    pol = sel.optimize_operating_point(
        tune_scores, tune_labels, calibrated_threshold=0.50,
        target_risk=0.01, min_coverage=0.80, enforce_upper_bound=False,
        category="bottle", provenance="real_public_dataset"
    )
    assert pol["status"] == PolicyStatus.VALID_EMPIRICAL_UNBOUNDED.value

    # Serialize & reload
    pol_path = str(tmp_path / "policy_bottle.json")
    digest = sel.save_policy(pol_path)
    assert len(digest) == 64

    reloaded = SelectivePredictor()
    loaded = reloaded.load_policy(pol_path)
    assert loaded["selected_delta"] == pol["selected_delta"]
    assert reloaded.uncertainty_band == pol["selected_delta"]

    # Audit on independent partition: insufficient N_def (30 < 299)
    audit_small = reloaded.audit_policy(
        np.concatenate([np.full(30, 0.1), np.full(30, 0.9)]),
        np.array([0] * 30 + [1] * 30),
        provenance="real_public_dataset"
    )
    assert audit_small["audit_status"] == "AUDIT_INSUFFICIENT_SAMPLE_SIZE_FOR_UPPER_BOUND"
    assert audit_small["passes_independent_audit"] is False

    # Audit on sufficient independent partition (320 zero-fail defects)
    audit_pass = reloaded.audit_policy(
        np.concatenate([np.full(320, 0.1), np.full(320, 0.9)]),
        np.array([0] * 320 + [1] * 320),
        provenance="real_public_dataset"
    )
    assert audit_pass["audit_status"] == "AUDIT_PASSED_STATISTICALLY_CERTIFIED"
    assert audit_pass["passes_independent_audit"] is True

    # Audit on synthetic data MUST NEVER certify production safety
    audit_synth = reloaded.audit_policy(
        np.concatenate([np.full(320, 0.1), np.full(320, 0.9)]),
        np.array([0] * 320 + [1] * 320),
        provenance="procedural_synthetic_benchmark_fixture"
    )
    assert audit_synth["passes_independent_audit"] is False
    assert "SYNTHETIC" in audit_synth["audit_status"]

    # Tamper detection
    with open(pol_path, "r", encoding="utf-8") as f:
        tampered = json.load(f)
    tampered["selected_delta"] = 0.999
    with open(pol_path, "w", encoding="utf-8") as f:
        json.dump(tampered, f)
    with pytest.raises(ValueError, match="TAMPERING"):
        SelectivePredictor().load_policy(pol_path)
