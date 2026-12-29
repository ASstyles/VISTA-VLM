"""
V7.2 Historical Comparison & Report Integrity Regression Tests.
===============================================================
Proves:
  1. Duplicated/aliased V7.0 vs V7.1 result objects are strictly rejected.
  2. Archived V7.0 (aa36918) and V7.1 (d8599f9) entries represent distinct
     executions with distinct commits, configs, and metrics.
  3. V7.2 release gate evaluation never reports PASS on synthetic-only data
     and never softens failed numerical targets to PARTIAL.
"""

from vista_vlm.evaluation.historical_comparison import (
    build_archived_v7_0_and_v7_1_entries,
    build_comparison_record,
    compute_metric_deltas,
    validate_historical_comparison,
)
from vista_vlm.evaluation.report_generator import (
    evaluate_release_gates,
    render_gate_matrix_markdown,
)


def test_duplicate_aliased_comparison_rejected():
    macro = {"image_auroc": {"mean": 0.96}, "pixel_auroc": {"mean": 0.98}}
    entry = build_comparison_record(
        model_version="7.1.0",
        source_commit="abc123",
        execution_mode="live",
        config={"epochs": 1},
        macro_metrics=macro,
        checkpoint_sha256="deadbeef",
    )
    ok, errors = validate_historical_comparison(entry, entry)
    assert ok is False
    assert any("INVALID_ALIAS" in e for e in errors)
    assert any("DUPLICATE_IDENTITY" in e for e in errors)
    assert any("DUPLICATE_CHECKPOINT" in e for e in errors)
    assert any("IDENTICAL_RESULTS" in e for e in errors)


def test_distinct_copies_with_identical_metrics_rejected():
    m1 = {"image_auroc": {"mean": 0.9618}}
    m2 = {"image_auroc": {"mean": 0.9618}}
    e1 = build_comparison_record("7.0.0", "c1", "live", {"a": 1}, m1, checkpoint_sha256="h1")
    e2 = build_comparison_record("7.1.0", "c2", "live", {"a": 2}, m2, checkpoint_sha256="h2")
    ok, errors = validate_historical_comparison(e1, e2)
    assert ok is False
    assert any("IDENTICAL_RESULTS" in e for e in errors)


def test_archived_v7_0_vs_v7_1_are_genuinely_distinct():
    e70, e71 = build_archived_v7_0_and_v7_1_entries()
    assert e70 is not None and e71 is not None
    ok, errors = validate_historical_comparison(e70, e71)
    assert ok is True, f"Unexpected errors: {errors}"
    deltas = compute_metric_deltas(e70["macro_metrics"], e71["macro_metrics"])
    assert deltas["image_auroc"] is not None
    # Archived V7.0 was 0.9305, V7.1 was 0.9618 -> delta +0.0313
    assert abs(deltas["image_auroc"] - 0.0313) < 1e-3


def test_release_gate_logic_never_passes_synthetic_as_real():
    macro = {
        "image_auroc": {"mean": 0.99},
        "pixel_auroc": {"mean": 0.995},
        "aupro": {"mean": 0.95},
        "iou": {"mean": 0.72},
        "dice": {"mean": 0.84},
        "false_alarm_rate": {"mean": 0.01},
    }
    gates_synth = evaluate_release_gates(
        macro_metrics=macro,
        gate_a_pass=True,
        gate_b_pass=False,
        selective_audit_pass=True,
        selective_audit_evidence="synthetic only",
        latency_p95_ms=550.0,
        latency_device="cpu",
        pilot_complete=False,
        real_data_available=False,
    )
    assert gates_synth["Gate_B_Real_Dataset_Validation"]["status"] == "BLOCKED"
    assert gates_synth["Gate_C_Detection_Localization"]["status"] == "BLOCKED_SYNTHETIC_ONLY"
    assert gates_synth["Gate_D_Selective_Risk_Policy"]["status"] == "BLOCKED"
    assert gates_synth["Gate_E_Inference_Latency"]["status"] == "FAIL"
    assert gates_synth["Gate_F_Industrial_Pilot"]["status"] == "BLOCKED"
    assert gates_synth["Gate_G_Functional_Safety"]["status"] == "RESTRICTED_ADVISORY_ONLY"


def test_release_gate_logic_fails_real_data_missing_targets():
    macro = {
        "image_auroc": {"mean": 0.96},  # < 0.98
        "pixel_auroc": {"mean": 0.991},
        "aupro": {"mean": 0.93},
        "iou": {"mean": 0.58},  # < 0.68
        "dice": {"mean": 0.72},  # < 0.80
        "false_alarm_rate": {"mean": 0.02},
    }
    gates = evaluate_release_gates(
        macro_metrics=macro,
        gate_a_pass=True,
        gate_b_pass=True,
        selective_audit_pass=False,
        selective_audit_evidence="Insufficient N_def",
        latency_p95_ms=85.0,
        latency_device="cuda:0",
        pilot_complete=False,
        real_data_available=True,
    )
    assert gates["Gate_C_Detection_Localization"]["status"] == "FAIL"
    assert len(gates["Gate_C_Detection_Localization"]["failed_criteria"]) == 3
    assert gates["Gate_D_Selective_Risk_Policy"]["status"] == "FAIL"
    assert gates["Gate_E_Inference_Latency"]["status"] == "PASS"

    md = render_gate_matrix_markdown({
        "metadata": {"vista_version": "7.2.0", "source_commit": "abc1234567", "dataset_provenance": "real", "timestamp": "now"},
        "gates": gates,
    })
    assert "`FAIL`" in md and "`PASS`" in md
