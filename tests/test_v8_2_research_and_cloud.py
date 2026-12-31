"""
VISTA-VLM V8.2 Comprehensive Regression, Architecture, Cloud & Integrity Tests.
"""
from __future__ import annotations

import ast
import json
import os
import py_compile

import numpy as np
import pytest
import torch

import vista_vlm
from vista_vlm.models.edge_v8_2 import VISTAEdgeFPNStudent, VISTAEdgeSTFPM
from vista_vlm.models.localization_v8_2 import (
    AdaptiveROIRefinerV2,
    compute_weighted_multilayer_distance,
    guided_filter_map,
    local_contrast_suppress,
    peak_relative_hysteresis_mask,
    score_shifted_grid_stride7,
)
from vista_vlm.models.tracks import VISTAFullDetector


def test_version_is_8_2_0():
    assert vista_vlm.__version__ == "8.2.0"


def test_guided_filter_preserves_shape_and_sharp_edges():
    guide = np.zeros((64, 64, 3), dtype=np.uint8)
    guide[:, 32:, :] = 255
    src = np.zeros((64, 64), dtype=np.float32)
    src[:, 30:34] = 0.5
    src[:, 34:] = 1.0
    out = guided_filter_map(guide, src, radius=4, eps=0.005)
    assert out.shape == (64, 64)
    assert np.isfinite(out).all()
    assert out[:, 48].mean() > out[:, 16].mean() + 0.5


def test_local_contrast_suppress_preserves_peak():
    amap = np.full((64, 64), 0.3, dtype=np.float32)
    amap[30:34, 30:34] = 1.0
    out = local_contrast_suppress(amap, bg_sigma=15.0, alpha=0.4)
    assert out.shape == amap.shape
    assert out[32, 32] > out[5, 5] + 0.5


def test_peak_relative_hysteresis_removes_isolated_weak_noise():
    amap = np.zeros((64, 64), dtype=np.float32)
    amap[10:15, 10:15] = 1.0   # strong peak
    amap[12:15, 15:18] = 0.40  # connected tail
    amap[50:54, 50:54] = 0.38  # weak isolated false positive below seed threshold
    mask = peak_relative_hysteresis_mask(amap, base_threshold=0.35, peak_ratio=0.50, min_comp_area=4)
    assert mask[12, 12] == 1
    assert mask[13, 16] == 1
    assert mask[52, 52] == 0


def test_weighted_multilayer_distance_runs_and_matches_shape():
    f4 = torch.randn(1, 384, 8, 8)
    f8 = torch.randn(1, 384, 8, 8)
    f12 = torch.randn(1, 384, 8, 8)
    mem = torch.nn.functional.normalize(torch.randn(50, 1152), p=2, dim=1)
    mem_nsq = (mem ** 2).sum(dim=1)
    amap = compute_weighted_multilayer_distance(
        [f4, f8, f12], mem, mem_nsq, layer_weights=(2.0, 1.0, 0.5), k_neighbors=3, out_size=64, smooth_sigma=0.0
    )
    assert amap.shape == (64, 64)
    assert np.isfinite(amap).all()


def test_shifted_grid_stride7_batches_all_shifts():
    x = torch.randn(1, 3, 56, 56)
    seen = []

    def _fn(batch):
        seen.append(batch.shape[0])
        return torch.ones(batch.shape[0], 1, 56, 56) * 0.5

    out = score_shifted_grid_stride7(x, _fn, patch_size=14)
    assert seen == [4]
    assert out.shape == (56, 56)
    assert np.allclose(out, 0.5, atol=1e-5)


def test_adaptive_roi_v2_early_exit_and_batched_fusion():
    ref = AdaptiveROIRefinerV2(trigger_threshold=0.5, roi_size_frac=0.45, max_rois=2, align_scores=True)
    low = np.full((128, 128), 0.2, dtype=np.float32)
    out_low, info_low = ref.refine_tensor_batched(torch.randn(1, 3, 128, 128), low, lambda b: b[:, :1])
    assert info_low["roi_triggered"] is False
    assert np.allclose(out_low, low)

    high = np.full((128, 128), 0.1, dtype=np.float32)
    high[25:35, 25:35] = 0.9
    high[95:105, 95:105] = 0.85
    calls = []

    def _score_batch(b):
        calls.append(b.shape[0])
        return torch.full((b.shape[0], 1, 128, 128), 0.8)

    out_high, info_high = ref.refine_tensor_batched(torch.randn(1, 3, 128, 128), high, _score_batch, out_size=128)
    assert info_high["roi_triggered"] is True
    assert info_high["num_rois"] == 2
    assert calls == [2]  # Single batched GPU pass!
    assert out_high.shape == (128, 128)


def test_vista_edge_stfpm_forward_and_loss_cpu():
    for bb in ("mobilenet_v3_small", "resnet18"):
        m = VISTAEdgeSTFPM(backbone=bb, pretrained_teacher=False, pretrained_student=False)
        x = torch.randn(2, 3, 128, 128)
        loss, details = m.compute_loss(x)
        assert torch.isfinite(loss)
        assert loss.requires_grad
        assert "loss_s1" in details
        out = m(x, out_size=(128, 128))
        assert out["anomaly_map"].shape == (2, 1, 128, 128)
        assert out["image_score"].shape == (2,)


def test_vista_edge_fpn_student_forward_cpu():
    m = VISTAEdgeFPNStudent(backbone="mobilenet_v3_small", pretrained=False)
    out = m(torch.randn(1, 3, 128, 128))
    assert out["anomaly_map"].shape == (1, 1, 128, 128)
    assert out["image_score"].shape == (1,)


def test_vista_full_per_category_memory_bank_swap_and_3layer_guide():
    model = VISTAFullDetector(
        image_size=112,
        pretrained=False,
        use_highres_skip=True,
        use_fpn_skip=True,
        use_category_conditioning=True,
        memory_guide_layers=[0, 1, 2],
    )
    mem_1152 = torch.nn.functional.normalize(torch.randn(32, 1152), p=2, dim=1)
    model.register_category_memory_bank(2, mem_1152, {"min": 0.1, "scale_range": 0.8})
    x = torch.randn(1, 3, 112, 112)
    out = model(x, category_ids=torch.tensor([2]))
    assert out["anomaly_map"].shape == (1, 1, 112, 112)
    assert out["memory_guide_map"] is not None
    assert model.core.nominal_memory.patches.shape == (32, 1152)


@pytest.mark.parametrize(
    "script_path",
    [
        "scripts/cloud/detect_runtime_v8_2.py",
        "scripts/cloud/prepare_v8_2_training.py",
        "scripts/cloud/run_v8_2_training.py",
        "scripts/cloud/resume_v8_2_training.py",
        "scripts/cloud/evaluate_v8_2_checkpoint.py",
        "scripts/cloud/export_v8_2_checkpoint.py",
        "scripts/cloud/verify_v8_2_artifact.py",
        "scripts/cloud/benchmark_v8_2.py",
        "scripts/run_v8_2_experiments.py",
    ],
)
def test_v8_2_cloud_scripts_compile(script_path):
    assert os.path.isfile(script_path)
    py_compile.compile(script_path, doraise=True)


@pytest.mark.parametrize(
    "nb_path",
    [
        "notebooks/cloud/colab_g4_v8_2_training.ipynb",
        "notebooks/cloud/kaggle_v8_2_training.ipynb",
    ],
)
def test_v8_2_notebooks_valid_json_and_python_ast(nb_path):
    assert os.path.isfile(nb_path)
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 5
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        assert "TODO" not in src, f"TODO found in {nb_path} cell {idx}"
        ast.parse(src)


def test_api_v8_2_tracks_and_research_metrics_endpoints():
    from vista_vlm.api.routes import get_available_tracks, get_research_metrics_v8_2

    tracks_resp = get_available_tracks()
    assert tracks_resp.status_code == 200
    data = json.loads(tracks_resp.body.decode("utf-8"))
    assert data["version"] == "8.2.0"
    track_ids = {t["id"] for t in data["tracks"]}
    assert {"VISTA-Memory", "VISTA-Full", "VISTA-Verify", "VISTA-Edge"}.issubset(track_ids)

    rm_resp = get_research_metrics_v8_2()
    assert rm_resp.status_code == 200
    rm = json.loads(rm_resp.body.decode("utf-8"))
    assert rm["schema_version"] == "8.2.0"


def test_run_v8_2_experiments_roi_and_full_smoke_cpu():
    """Regression test exercising the exact benchmark helper paths fixed for F821 (`enc`, `fm`)."""
    from scripts.run_v8_2_experiments import _score_batch_dinov2
    from vista_vlm.models.backbones.dinov2 import dinov2_vits14

    enc = dinov2_vits14(img_size=112, out_indices=[4, 8, 12], pretrained=False).eval()
    mem = torch.nn.functional.normalize(torch.randn(16, 1152), p=2, dim=1)
    mem_nsq = (mem ** 2).sum(dim=1)
    x = torch.randn(1, 3, 112, 112)

    base_map = _score_batch_dinov2(enc, x, mem, mem_nsq, k_neighbors=3, agg="mean", out_size=112, smooth_sigma=1.0)
    assert base_map.shape == (1, 1, 112, 112)
    assert torch.isfinite(base_map).all()

    refiner = AdaptiveROIRefinerV2(trigger_threshold=0.0, roi_size_frac=0.5, max_rois=2, min_box_px=32)
    fused, info = refiner.refine_tensor_batched(
        x,
        base_map.squeeze().cpu().numpy(),
        lambda bx, _e=enc, _m=mem, _n=mem_nsq: _score_batch_dinov2(
            _e, bx, _m, _n, k_neighbors=3, agg="mean", out_size=112, smooth_sigma=1.0
        ),
        out_size=112,
    )
    assert info["roi_triggered"] is True
    assert fused.shape == (112, 112)
    assert np.isfinite(fused).all()

    fm = VISTAFullDetector(
        image_size=112,
        pretrained=False,
        use_highres_skip=True,
        use_fpn_skip=True,
        use_category_conditioning=True,
        memory_guide_layers=[0, 1, 2],
    ).eval()
    fm.register_category_memory_bank(1, mem, {"min": 0.0, "scale_range": 1.0})
    cid = torch.tensor([1], dtype=torch.long)
    with torch.inference_mode():
        out = fm(x, category_ids=cid)
    assert out["anomaly_map"].shape == (1, 1, 112, 112)
    assert torch.isfinite(out["anomaly_map"]).all()
    assert torch.isfinite(out["image_score"]).all()


def test_missing_checkpoint_and_missing_dataset_fail_loudly():
    from vista_vlm.cloud.runtime import load_resumable_checkpoint
    from vista_vlm.data.visa import VisADataset

    dummy = torch.nn.Linear(2, 2)
    with pytest.raises(FileNotFoundError):
        load_resumable_checkpoint("checkpoints/__definitely_missing__.ckpt", model=dummy)

    with pytest.raises((FileNotFoundError, ValueError, RuntimeError)):
        VisADataset("data/__nonexistent_dataset_root__", category="candle", split="test")


def test_canonical_benchmark_manifest_hash_and_seed_reproducibility():
    import hashlib
    from vista_vlm.training.trainer import set_deterministic_seed

    set_deterministic_seed(123)
    a = torch.randn(4, 4)
    set_deterministic_seed(123)
    b = torch.randn(4, 4)
    assert torch.equal(a, b)

    path = "data/manifests/real/visa_v8_2_canonical_benchmark.json"
    if not os.path.isfile(path):
        pytest.skip("Canonical manifest not present")
    with open(path, "r", encoding="utf-8") as f:
        canon = json.load(f)
    test_ids = sorted(canon["test_sample_ids"])
    expected_sha = hashlib.sha256("\n".join(test_ids).encode("utf-8")).hexdigest()
    assert canon["test_sample_ids_sha256"] == expected_sha
    assert len(test_ids) == canon["test_sample_count"]


def test_ci_workflow_yaml_and_quality_gates():
    import yaml

    with open(".github/workflows/ci.yml", "r", encoding="utf-8") as f:
        wf = yaml.safe_load(f)
    # PyYAML parses bare `on` as boolean True
    on_block = wf.get("on", wf.get(True, {}))
    assert "v8.2-autonomous-research-cloud-training" in on_block["push"]["branches"]
    assert wf["permissions"]["contents"] == "read"
    for job_name in ("lint", "frontend", "test", "docker"):
        job = wf["jobs"][job_name]
        assert not job.get("continue-on-error", False)
        for step in job.get("steps", []):
            assert not step.get("continue-on-error", False)
            run_cmd = step.get("run", "")
            assert "|| true" not in run_cmd
