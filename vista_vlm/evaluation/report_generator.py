"""
Single-Source-of-Truth Qualification Report Generator (V7.2).
=============================================================
Eliminates manual transcription discrepancies (such as V7.1's README claiming
Gate C = PARTIAL while machine-generated JSON reported Gate C = FAIL).

All release gate tables, benchmark summaries, qualification reports, and README
gate blocks are rendered programmatically from the authoritative JSON report.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List

README_START_MARKER = "<!-- AUTO-GENERATED-GATES:START -->"
README_END_MARKER = "<!-- AUTO-GENERATED-GATES:END -->"

# Formal V7.2 research target thresholds (defined BEFORE viewing test results)
V7_2_TARGETS = {
    "image_auroc": 0.98,
    "pixel_auroc": 0.99,
    "aupro": 0.92,
    "iou": 0.68,
    "dice": 0.80,
    "false_alarm_rate_max": 0.05,
    "autonomous_coverage_min": 0.80,
    "p95_latency_ms_max": 100.0,
}


def evaluate_release_gates(
    macro_metrics: Dict[str, Any],
    gate_a_pass: bool,
    gate_b_pass: bool,
    selective_audit_pass: bool,
    selective_audit_evidence: str,
    latency_p95_ms: float | None,
    latency_device: str,
    pilot_complete: bool = False,
    real_data_available: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """
    Deterministic, strict V7.2 gate evaluation logic (Gates A through G).
    A gate NEVER reports PASS using synthetic-only data when real data is required.
    A gate NEVER reports PARTIAL when required numerical criteria failed.
    """
    img_auroc = float(macro_metrics["image_auroc"]["mean"])
    pix_auroc = float(macro_metrics["pixel_auroc"]["mean"])
    aupro = float(macro_metrics["aupro"]["mean"])
    iou = float(macro_metrics["iou"]["mean"])
    dice = float(macro_metrics["dice"]["mean"])
    far = float(macro_metrics["false_alarm_rate"]["mean"])

    failed_criteria: List[str] = []
    if img_auroc < V7_2_TARGETS["image_auroc"]:
        failed_criteria.append(f"Image AUROC {img_auroc:.4f} < {V7_2_TARGETS['image_auroc']:.2f}")
    if pix_auroc < V7_2_TARGETS["pixel_auroc"]:
        failed_criteria.append(f"Pixel AUROC {pix_auroc:.4f} < {V7_2_TARGETS['pixel_auroc']:.2f}")
    if aupro < V7_2_TARGETS["aupro"]:
        failed_criteria.append(f"AUPRO {aupro:.4f} < {V7_2_TARGETS['aupro']:.2f}")
    if iou < V7_2_TARGETS["iou"]:
        failed_criteria.append(f"IoU {iou:.4f} < {V7_2_TARGETS['iou']:.2f}")
    if dice < V7_2_TARGETS["dice"]:
        failed_criteria.append(f"Dice {dice:.4f} < {V7_2_TARGETS['dice']:.2f}")
    if far > V7_2_TARGETS["false_alarm_rate_max"]:
        failed_criteria.append(f"FAR {far:.2%} > {V7_2_TARGETS['false_alarm_rate_max']:.0%}")

    if not real_data_available:
        gate_c_status = "BLOCKED_SYNTHETIC_ONLY"
        gate_c_evidence = (
            f"External real datasets unavailable (Gate B BLOCKED). Synthetic-only macro results: "
            f"Image AUROC={img_auroc:.4f}, Pixel AUROC={pix_auroc:.4f}, AUPRO={aupro:.4f}, "
            f"IoU={iou:.4f}, Dice={dice:.4f}, FAR={far:.2%}. "
            + (f"Targets missed even on synthetic: {'; '.join(failed_criteria)}." if failed_criteria else "All numeric targets met on synthetic only.")
        )
    elif not failed_criteria:
        gate_c_status = "PASS"
        gate_c_evidence = (
            f"All targets met on genuine external data: Image AUROC={img_auroc:.4f}, "
            f"Pixel AUROC={pix_auroc:.4f}, AUPRO={aupro:.4f}, IoU={iou:.4f}, Dice={dice:.4f}, FAR={far:.2%}."
        )
    else:
        gate_c_status = "FAIL"
        gate_c_evidence = (
            f"Failed required criteria on external data: {'; '.join(failed_criteria)}."
        )

    if latency_p95_ms is None:
        gate_e_status = "UNMEASURED"
        gate_e_evidence = "Inference latency benchmark not recorded."
    elif latency_p95_ms < V7_2_TARGETS["p95_latency_ms_max"]:
        gate_e_status = "PASS"
        gate_e_evidence = f"Warm P95 latency {latency_p95_ms:.2f} ms < 100.0 ms on {latency_device}."
    else:
        gate_e_status = "FAIL"
        gate_e_evidence = f"Warm P95 latency {latency_p95_ms:.2f} ms >= 100.0 ms target on {latency_device}."

    return {
        "Gate_A_Software_Engineering": {
            "status": "PASS" if gate_a_pass else "FAIL",
            "evidence": "Automated pytest suite, packaging, and frontend build checks executed (see CI/test report for exact counts).",
        },
        "Gate_B_Real_Dataset_Validation": {
            "status": "PASS" if gate_b_pass else "BLOCKED",
            "evidence": (
                "Genuine external industrial datasets acquired, checksum-verified, and validated."
                if gate_b_pass
                else "Genuine external industrial datasets (MVTec AD, VisA, BTAD, MPDD) are not mounted in data/real/. Synthetic fixtures isolated."
            ),
        },
        "Gate_C_Detection_Localization": {
            "status": gate_c_status,
            "failed_criteria": failed_criteria,
            "evidence": gate_c_evidence,
        },
        "Gate_D_Selective_Risk_Policy": {
            "status": "PASS" if (selective_audit_pass and real_data_available) else (
                "BLOCKED" if not real_data_available else "FAIL"
            ),
            "evidence": selective_audit_evidence,
        },
        "Gate_E_Inference_Latency": {
            "status": gate_e_status,
            "p95_latency_ms": latency_p95_ms,
            "device": latency_device,
            "evidence": gate_e_evidence,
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
            "evidence": "Non-safety-related advisory quality inspection software. No SIL (IEC 61508) or PL (ISO 13849-1) certification claimed. Hardware E-stops must remain independent.",
        },
    }


def render_gate_matrix_markdown(report: Dict[str, Any]) -> str:
    """Renders the authoritative Markdown Release Gate Matrix table directly from JSON."""
    gates = report["gates"]
    meta = report["metadata"]
    lines = [
        "| Gate | Acceptance Requirement | Status | Machine-Generated Evidence |",
        "|---|---|:---:|---|",
    ]
    labels = [
        ("Gate_A_Software_Engineering", "Gate A", "Engineering, tests, packaging & CI"),
        ("Gate_B_Real_Dataset_Validation", "Gate B", "Genuine industrial dataset validation"),
        ("Gate_C_Detection_Localization", "Gate C", "Detection & localization criteria on real data"),
        ("Gate_D_Selective_Risk_Policy", "Gate D", "Selective risk policy on independent observations"),
        ("Gate_E_Inference_Latency", "Gate E", "Inference latency (<100 ms P95 on target HW)"),
        ("Gate_F_Industrial_Pilot", "Gate F", "Physical industrial pilot completed"),
        ("Gate_G_Functional_Safety", "Gate G", "Functional safety boundary documented"),
    ]
    for key, short_name, req in labels:
        g = gates.get(key, {"status": "MISSING", "evidence": "Not present in report JSON."})
        lines.append(f"| **{short_name}** | {req} | `{g['status']}` | {g['evidence']} |")
    lines.append("")
    lines.append(
        f"_Source of truth: `reports/v7_qualification/v7_2_qualification_report.json` | "
        f"Version `{meta.get('vista_version')}` | Commit `{str(meta.get('source_commit', 'unknown'))[:10]}` | "
        f"Provenance `{meta.get('dataset_provenance', 'unknown')}` | Timestamp `{meta.get('timestamp')}`_"
    )
    return "\n".join(lines)


def render_qualification_report_markdown(report: Dict[str, Any]) -> str:
    """Renders full V7.2 qualification report Markdown from JSON."""
    meta = report["metadata"]
    t1 = report["tracks"]["track_1_in_domain"]
    macro = t1["macro_metrics"]
    per_cat = t1["per_category"]

    lines = [
        "# VISTA-VLM V7.2 — Authoritative Qualification Report",
        "",
        "This report is **auto-generated** from `reports/v7_qualification/v7_2_qualification_report.json` by `vista_vlm/evaluation/report_generator.py`. No metrics are manually transcribed.",
        "",
        "## 1. Execution Provenance & Reproducibility Metadata",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Version | `{meta.get('vista_version')}` |",
        f"| Source Commit | `{meta.get('source_commit')}` |",
        f"| Config SHA-256 | `{meta.get('config_sha256')}` |",
        f"| Dataset Provenance | `{meta.get('dataset_provenance')}` (`is_real={meta.get('is_real')}`) |",
        f"| Evaluation Protocol | `{meta.get('split_protocol')}` |",
        f"| Seed | `{meta.get('seed')}` |",
        f"| Timestamp | `{meta.get('timestamp')}` |",
        f"| Device / Hardware | `{meta.get('device')}` ({meta.get('hardware_summary', 'unspecified')}) |",
        f"| Python / PyTorch | `{meta.get('python_version')}` / `{meta.get('torch_version')}` |",
        f"| Backbone Weights | `{meta.get('backbone_weights_status', 'uninitialized_random_frozen')}` |",
        "",
        "## 2. Release Gate Matrix",
        "",
        render_gate_matrix_markdown(report),
        "",
        "## 3. Track 1 — Macro Benchmark Summary",
        "",
        "| Model | Image AUROC | Pixel AUROC | AUPRO | IoU | Dice | False Alarm Rate |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m_name, st in macro.items():
        lines.append(
            f"| **{m_name}** | {st['image_auroc']['mean']:.4f} ± {st['image_auroc']['std']:.4f} | "
            f"{st['pixel_auroc']['mean']:.4f} ± {st['pixel_auroc']['std']:.4f} | "
            f"{st['aupro']['mean']:.4f} ± {st['aupro']['std']:.4f} | "
            f"{st['iou']['mean']:.4f} | {st['dice']['mean']:.4f} | "
            f"{st['false_alarm_rate']['mean']:.2%} |"
        )

    lines.extend([
        "",
        "### Per-Category VISTA-VLM V7.2 Results (Synthetic Regression Fixtures — NOT Real Industrial Data)",
        "",
        "| Category | Provenance | Best Ep | Img AUROC | Pix AUROC | AUPRO | IoU | Dice | Policy Status | Coverage | FP / Def Acc |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ])
    for cname, cdata in per_cat.items():
        vr = cdata.get("VISTA-VLM V7.2", {})
        sp = vr.get("selective_prediction", {})
        tr = vr.get("training_summary", {})
        lines.append(
            f"| `{cname}` | `{cdata.get('provenance')}` | {tr.get('best_epoch', 'n/a')} | "
            f"{vr['image_level']['auroc']:.4f} | {vr['pixel_level']['pixel_auroc']:.4f} | "
            f"{vr['pixel_level']['aupro']:.4f} | {vr['pixel_level']['iou']:.4f} | {vr['pixel_level']['dice']:.4f} | "
            f"`{sp.get('policy_status', 'n/a')}` | {sp.get('coverage', 0.0):.2%} | "
            f"{sp.get('false_passes', 0)} / {sp.get('defective_accepted', 0)} |"
        )

    hist = report.get("historical_comparison", {})
    if hist:
        lines.extend([
            "",
            "## 4. Historical Comparison Summary",
            "",
            f"- Integrity Check Passed: `{hist.get('validation_passed')}`",
            f"- Details: see [V7_2_HISTORICAL_COMPARISON.md](V7_2_HISTORICAL_COMPARISON.md).",
        ])

    return "\n".join(lines) + "\n"


def update_readme_gates_block(readme_path: str, report: Dict[str, Any]) -> None:
    """Updates the auto-generated release gate matrix inside README.md."""
    if not os.path.exists(readme_path):
        return
    with open(readme_path, "r", encoding="utf-8") as f:
        content = f.read()

    block = f"{README_START_MARKER}\n{render_gate_matrix_markdown(report)}\n{README_END_MARKER}"
    pattern = re.compile(
        re.escape(README_START_MARKER) + r".*?" + re.escape(README_END_MARKER),
        re.DOTALL,
    )
    if pattern.search(content):
        new_content = pattern.sub(block, content)
    else:
        return
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(new_content)


def generate_all_reports_from_json(
    json_path: str,
    qual_md_path: str = "reports/V7_2_QUALIFICATION_REPORT.md",
    gate_md_path: str = "reports/V7_2_RELEASE_GATE_MATRIX.md",
    readme_path: str = "README.md",
) -> None:
    with open(json_path, "r", encoding="utf-8") as f:
        report = json.load(f)

    os.makedirs(os.path.dirname(qual_md_path) or ".", exist_ok=True)
    with open(qual_md_path, "w", encoding="utf-8") as f:
        f.write(render_qualification_report_markdown(report))

    gate_doc = (
        "# VISTA-VLM V7.2 — Release Gate Matrix\n\n"
        "Auto-generated directly from machine-readable qualification JSON. "
        "No manual status overrides permitted.\n\n"
        + render_gate_matrix_markdown(report)
        + "\n"
    )
    with open(gate_md_path, "w", encoding="utf-8") as f:
        f.write(gate_doc)

    update_readme_gates_block(readme_path, report)
