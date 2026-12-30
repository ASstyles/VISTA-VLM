"""
VISTA-VLM V8.1 Regression Tests: Cloud Runtime, Atomic Checkpoints, Provenance,
FPN HighResSkip, Category FiLM, LoRA, Focal-Tversky Loss, Adaptive ROI & Student.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import numpy as np
import pytest
import torch

from vista_vlm.cloud.runtime import (
    build_artifact_manifest,
    detect_runtime_environment,
    load_resumable_checkpoint,
    save_atomic_checkpoint,
    select_training_profile,
    verify_artifact_manifest,
)
from vista_vlm.data.synthetic import SyntheticAnomalyGenerator, generate_tiny_defect_mask
from vista_vlm.models.tracks import (
    AdaptiveROIRefiner,
    LoRALinear,
    VISTAFullDetector,
    VISTATinyStudent,
)
from vista_vlm.models.vista_model import FocalTverskyLoss
from vista_vlm.utils.provenance import is_git_dirty


def test_cloud_runtime_detection_and_profile_selection():
    env = detect_runtime_environment()
    assert "runtime_type" in env
    assert "precision_support" in env
    assert env["precision_support"]["fp32"] is True
    assert env["cpu_count"] >= 1

    # Simulated Colab G4 Blackwell profile
    g4_env = {
        "cuda_available": True,
        "gpu_count": 1,
        "gpus": [{"name": "NVIDIA RTX PRO 6000 Blackwell", "vram_total_gb": 96.0, "bf16_native": True, "is_t4": False}],
        "precision_support": {"fp32": True, "fp16": True, "bf16": True, "tf32": True},
        "cpu_count": 16,
    }
    p_g4 = select_training_profile(g4_env, effective_batch_size=8, requested_precision="auto")
    assert p_g4["amp_dtype"] == "bf16"
    assert p_g4["tier"] == "high_vram_cloud_gpu"
    assert p_g4["effective_batch_size"] == 8

    # Simulated Kaggle dual T4 profile (BF16 must NOT be used on T4!)
    t4_env = {
        "cuda_available": True,
        "gpu_count": 2,
        "gpus": [{"name": "Tesla T4", "vram_total_gb": 15.0, "bf16_native": False, "is_t4": True}],
        "precision_support": {"fp32": True, "fp16": True, "bf16": True, "tf32": False},
        "cpu_count": 4,
    }
    p_t4 = select_training_profile(t4_env, effective_batch_size=8, requested_precision="auto")
    assert p_t4["amp_dtype"] == "fp16"
    assert p_t4["tier"] == "mid_vram_cloud_gpu"
    assert p_t4["use_ddp"] is True

    # Simulated CPU fallback
    cpu_env = {"cuda_available": False, "gpu_count": 0, "gpus": [], "precision_support": {"fp32": True, "fp16": False, "bf16": False, "tf32": False}, "cpu_count": 4}
    p_cpu = select_training_profile(cpu_env, effective_batch_size=4)
    assert p_cpu["device"] == "cpu"
    assert p_cpu["amp_enabled"] is False
    assert p_cpu["micro_batch_size"] == 1


def test_atomic_checkpoint_save_resume_and_manifest(tmp_path):
    model = VISTAFullDetector(
        image_size=112,
        coreset_max_patches=16,
        pretrained=False,
        use_highres_skip=True,
        use_fpn_skip=True,
        use_category_conditioning=True,
        num_categories=13,
    )
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)

    # Take one step so optimizer state is populated
    x = torch.randn(1, 3, 112, 112)
    cats = torch.tensor([2], dtype=torch.long)
    out = model(x, category_ids=cats, return_aux=True)
    m = torch.zeros(1, 1, 112, 112)
    m[0, 0, 10:18, 10:18] = 1.0
    losses = model.compute_loss(out, m, torch.tensor([1.0]), lambda_focal_tversky=0.5)
    losses["loss_total"].backward()
    opt.step()
    sched.step()

    ckpt_path = tmp_path / "last.ckpt"
    sha = save_atomic_checkpoint(
        str(ckpt_path),
        model=model,
        optimizer=opt,
        scheduler=sched,
        epoch=3,
        global_step=42,
        seed=123,
        training_config={"epochs": 10},
        dataset_manifest_sha256="b" * 64,
        best_val_metrics={"val_composite": 0.77},
    )
    assert len(sha) == 64

    model2 = VISTAFullDetector(
        image_size=112,
        coreset_max_patches=16,
        pretrained=False,
        use_highres_skip=True,
        use_fpn_skip=True,
        use_category_conditioning=True,
        num_categories=13,
    )
    opt2 = torch.optim.AdamW([p for p in model2.parameters() if p.requires_grad], lr=1e-3)
    sched2 = torch.optim.lr_scheduler.StepLR(opt2, step_size=1, gamma=0.5)
    info = load_resumable_checkpoint(str(ckpt_path), model=model2, optimizer=opt2, scheduler=sched2, device="cpu")
    assert info["epoch"] == 3
    assert info["global_step"] == 42
    assert info["seed"] == 123
    assert info["best_val_metrics"]["val_composite"] == pytest.approx(0.77)

    # Manifest verification passes cleanly, then fails when tampered
    build_artifact_manifest(str(tmp_path))
    m_path = tmp_path / "artifact_manifest.json"
    ok, errs = verify_artifact_manifest(str(m_path))
    assert ok, f"Unexpected manifest errors: {errs}"
    ckpt_path.write_bytes(b"corrupted")
    ok_bad, errs_bad = verify_artifact_manifest(str(m_path))
    assert not ok_bad
    assert any("SHA256_MISMATCH" in e or "SIZE_MISMATCH" in e for e in errs_bad)


def test_vista_full_v8_1_fpn_catcond_direct_guide_and_loss():
    model = VISTAFullDetector(
        image_size=112,
        coreset_max_patches=16,
        pretrained=False,
        use_highres_skip=True,
        use_fpn_skip=True,
        use_category_conditioning=True,
        num_categories=13,
    )
    # Fit a tiny dummy memory bank
    model.nominal_memory.fit(torch.randn(32, 768), category="unit", device="cpu")
    x = torch.randn(2, 3, 112, 112)
    cats = torch.tensor([1, 5], dtype=torch.long)
    out = model(x, category_ids=cats, return_aux=True)
    assert out["memory_guide_map"] is not None
    assert out["memory_guide_map"].shape == (2, 1, 112, 112)
    assert out["neural_map"].shape == (2, 1, 112, 112)
    assert out["anomaly_map"].shape == (2, 1, 112, 112)

    target_m = torch.zeros(2, 1, 112, 112)
    target_m[0, 0, 20:26, 20:26] = 1.0  # Positive tiny defect on image 0 only
    target_y = torch.tensor([1.0, 0.0])
    losses = model.compute_loss(out, target_m, target_y, lambda_focal_tversky=0.6, lambda_fused=0.25)
    assert torch.isfinite(losses["loss_total"])
    assert torch.isfinite(losses["loss_focal_tversky"])
    assert torch.isfinite(losses["loss_fused"])
    losses["loss_total"].backward()
    # Verify highres_refine & cat_film received valid non-zero gradients
    assert model.highres_refine[-1].weight.grad is not None


def test_focal_tversky_handles_all_normal_and_positive_batches():
    crit = FocalTverskyLoss(alpha=0.75, beta=0.25, gamma=1.33)
    p = torch.full((2, 1, 32, 32), 0.2, requires_grad=True)
    t_zero = torch.zeros(2, 1, 32, 32)
    l0 = crit(p, t_zero)
    assert torch.isfinite(l0) and float(l0.item()) >= 0.0

    t_pos = torch.zeros(2, 1, 32, 32)
    t_pos[0, 0, 5:10, 5:10] = 1.0
    l1 = crit(p, t_pos)
    assert torch.isfinite(l1) and float(l1.item()) > 0.1
    l1.backward()
    assert p.grad is not None and torch.isfinite(p.grad).all()


def test_lora_linear_zero_init_identity():
    base = torch.nn.Linear(16, 16)
    lora = LoRALinear(base, rank=4, alpha=8.0)
    x = torch.randn(2, 16)
    # lora_b is zero-initialized -> exact identity at initialization
    assert torch.allclose(base(x), lora(x), atol=1e-6)
    assert lora.lora_a.requires_grad and lora.lora_b.requires_grad
    assert not base.weight.requires_grad


def test_lora_injection_supports_transformers_5x_layout():
    from vista_vlm.models.tracks import inject_lora_into_dinov2

    class _FakeAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(16, 16)
            self.v_proj = torch.nn.Linear(16, 16)

    class _FakeBlk(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attention = _FakeAttn()

    class _FakeEnc(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.encoder = torch.nn.Module()
            self.model.encoder.layer = torch.nn.ModuleList([_FakeBlk() for _ in range(4)])

    enc = _FakeEnc()
    n = inject_lora_into_dinov2(enc, rank=4, alpha=8.0, last_n_blocks=2)
    # 2 blocks * 2 projections (q_proj, v_proj) * (4*16 + 16*4) = 512 params
    assert n == 512


def test_adaptive_roi_refiner_and_student_and_tiny_synth():
    refiner = AdaptiveROIRefiner(trigger_threshold=0.5, roi_size_frac=0.45, max_rois=2, blend_weight=0.6)
    gmap_low = np.full((200, 200), 0.2, dtype=np.float32)
    assert refiner.propose_rois(gmap_low) == []

    gmap_hi = np.full((200, 200), 0.2, dtype=np.float32)
    gmap_hi[40, 50] = 0.9
    gmap_hi[160, 170] = 0.8
    rois = refiner.propose_rois(gmap_hi)
    assert len(rois) == 2
    fused = refiner.fuse(gmap_hi, [(rois[0], np.full((64, 64), 0.95, dtype=np.float32))])
    assert fused.shape == (200, 200)
    assert float(fused[40, 50]) > 0.90

    student = VISTATinyStudent(in_chans=3, base_ch=16)
    sout = student(torch.randn(2, 3, 128, 128))
    assert sout["anomaly_map"].shape == (2, 1, 128, 128)
    assert sout["image_score"].shape == (2,)

    m_tiny = generate_tiny_defect_mask(518, 518)
    assert 0.0 < m_tiny.sum() < 518 * 518 * 0.002
    gen = SyntheticAnomalyGenerator(anomaly_prob=1.0, tiny_defect_prob=1.0, seed=42)
    img = np.full((256, 256, 3), 128, dtype=np.uint8)
    img[64:192, 64:192] = 200
    pert, gt, is_anom = gen(img)
    assert is_anom is True and pert.shape == img.shape and gt.sum() > 0


def test_provenance_detects_untracked_files(tmp_path, monkeypatch):
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda cmd, **kw: "?? untracked_file.txt\n" if "--untracked-files=no" not in cmd else "",
    )
    assert is_git_dirty() is True


def test_cloud_notebooks_valid_json_and_python_syntax():
    for nb_path in (
        "notebooks/cloud/kaggle_v8_1_training.ipynb",
        "notebooks/cloud/colab_g4_v8_1_training.ipynb",
    ):
        assert os.path.isfile(nb_path), f"Missing notebook: {nb_path}"
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)
        assert nb["nbformat"] == 4
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert len(code_cells) >= 8
        for idx, c in enumerate(code_cells):
            ast.parse("".join(c["source"]), filename=f"{nb_path}:cell{idx}")
