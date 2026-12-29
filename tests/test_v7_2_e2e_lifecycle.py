"""
V7.2 Complete End-to-End Lifecycle Integration Test.
====================================================
Exercises the entire verified pipeline on lightweight deterministic data:
  Training (multi-epoch, memory-first) -> Model Selection (disjoint val) ->
  Split Conformal Calibration -> Policy Tuning -> Independent Risk Audit ->
  Final Test Evaluation -> Checkpoint Reload -> API Inference Readiness.
"""

import io
import os
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from fastapi import UploadFile

import vista_vlm
import vista_vlm.api.routes as routes
from vista_vlm.api.routes import inspect_image, readiness_check
from vista_vlm.calibration.conformal import ConformalCalibrator
from vista_vlm.calibration.ood import OODDetector
from vista_vlm.calibration.selective import SelectivePredictor
from vista_vlm.evaluation.benchmark_runner import evaluate_vista_model
from vista_vlm.models.pipeline import VISTAInspectionPipeline
from vista_vlm.models.vista_model import VISTAAnomalyModel
from vista_vlm.training.trainer import TrainerConfig, VISTATrainer


class _SynthLifecycleDataset(Dataset):
    def __init__(self, n: int, image_size: int = 112, with_defect: bool = False, seed: int = 0):
        self.n = n
        self.sz = image_size
        self.with_defect = with_defect
        g = torch.Generator().manual_seed(seed)
        self.imgs = torch.rand(n, 3, image_size, image_size, generator=g) * 0.2 + 0.4

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        x = self.imgs[idx].clone()
        mask = torch.zeros(1, self.sz, self.sz)
        label = torch.tensor(0.0, dtype=torch.float32)
        if self.with_defect and idx % 2 == 1:
            s = self.sz // 3
            e = s + self.sz // 3
            x[:, s:e, s:e] = 3.5
            mask[:, s:e, s:e] = 1.0
            label = torch.tensor(1.0, dtype=torch.float32)
        return {"image": x, "mask": mask, "label": label}


def test_full_v7_2_lifecycle(tmp_path):
    sz = 112
    train_loader = DataLoader(_SynthLifecycleDataset(4, sz, False, seed=1), batch_size=2)
    sel_loader = DataLoader(_SynthLifecycleDataset(2, sz, True, seed=2), batch_size=2)
    cal_loader = DataLoader(_SynthLifecycleDataset(20, sz, False, seed=3), batch_size=4)
    tune_loader = DataLoader(_SynthLifecycleDataset(6, sz, True, seed=4), batch_size=2)
    audit_loader = DataLoader(_SynthLifecycleDataset(6, sz, True, seed=5), batch_size=2)
    test_loader = DataLoader(_SynthLifecycleDataset(6, sz, True, seed=6), batch_size=2)

    # 1. Memory-first multi-epoch training + independent model selection
    model = VISTAAnomalyModel(embed_dim=384, proj_dim=64, image_size=sz, coreset_max_patches=48, category="part_a", pretrained=False)
    cfg = TrainerConfig(
        epochs=2, batch_size=2, lr=1e-3, image_size=sz, memory_max_patches=48,
        device="cpu", checkpoint_dir=str(tmp_path), checkpoint_name="part_a.pth",
        compute_aupro_during_val=False,
    )
    train_res = VISTATrainer(cfg).fit(model, train_loader=train_loader, val_loader=sel_loader, category="part_a")
    assert os.path.exists(train_res.best_checkpoint_path)
    assert model.is_memory_guided

    # 2. Split-conformal calibration (n=20 >= 19 for alpha=0.05) + OOD fitting
    cal_scores, cal_feats = [], []
    model.eval()
    with torch.inference_mode():
        for b in cal_loader:
            out = model(b["image"])
            cal_scores.extend(out["image_score"].numpy().tolist())
            cal_feats.append(out["global_features"].numpy())
    cal = ConformalCalibrator(target_false_alarm_rate=0.05)
    tau = cal.fit(cal_scores, category="part_a")
    cal_path = str(tmp_path / "cal.json")
    cal.save(cal_path)

    ood = OODDetector(metric="mahalanobis", threshold_percentile=98.0)
    ood.fit(np.concatenate(cal_feats, axis=0), category="part_a")
    ood_path = str(tmp_path / "ood.json")
    ood.save(ood_path)

    # 3. Selective policy tuning on val_tuning (separate from val_risk_audit and test)
    tune_s, tune_y = [], []
    with torch.inference_mode():
        for b in tune_loader:
            out = model(b["image"])
            tune_s.extend(out["image_score"].numpy().tolist())
            tune_y.extend([int(v) for v in b["label"].numpy().tolist()])
    sel = SelectivePredictor(confidence_level=0.95)
    policy = sel.optimize_operating_point(
        tune_s, tune_y, calibrated_threshold=tau, target_risk=0.05, min_coverage=0.50,
        enforce_upper_bound=False, category="part_a", provenance="procedural_synthetic_benchmark_fixture"
    )
    pol_path = str(tmp_path / "policy.json")
    sel.save_policy(pol_path, policy=policy)

    # 4. Independent risk audit on val_risk_audit
    audit_s, audit_y = [], []
    with torch.inference_mode():
        for b in audit_loader:
            out = model(b["image"])
            audit_s.extend(out["image_score"].numpy().tolist())
            audit_y.extend([int(v) for v in b["label"].numpy().tolist()])
    audit = sel.audit_policy(audit_s, audit_y, provenance="procedural_synthetic_benchmark_fixture")
    assert audit["passes_independent_audit"] is False  # synthetic must NEVER certify

    # 5. Final untouched test evaluation
    test_res = evaluate_vista_model(model, test_loader, device="cpu", calibrated_threshold=tau)
    assert "auroc" in test_res["image_level"]
    assert "pixel_auroc" in test_res["pixel_level"]

    # 6. Checkpoint reload & API inference readiness
    reloaded_model = VISTAAnomalyModel(embed_dim=384, proj_dim=64, image_size=sz, coreset_max_patches=48, category="part_a", pretrained=False)
    reloaded_model.load_checkpoint(train_res.best_checkpoint_path, device="cpu", expected_category="part_a")
    assert reloaded_model.is_memory_guided

    orig_pipeline = routes.pipeline_instance
    try:
        from vista_vlm.config.schema import VISTAConfig, ModelConfig
        pipe = VISTAInspectionPipeline(config=VISTAConfig(model=ModelConfig(pretrained=False)), device="cpu")
        pipe.model = reloaded_model
        pipe.calibrator = ConformalCalibrator()
        pipe.calibrator.load(cal_path)
        pipe.ood_detector = OODDetector()
        pipe.ood_detector.load(ood_path)
        pipe.selective_predictor = SelectivePredictor()
        pipe.selective_predictor.load_policy(pol_path)
        pipe.transform = type(pipe.transform)(image_size=sz, is_training=False)
        routes.pipeline_instance = pipe

        ready = readiness_check()
        assert ready["status"] == "ready"
        assert ready["version"] == vista_vlm.__version__

        buf = io.BytesIO()
        Image.new("RGB", (sz, sz), (128, 128, 128)).save(buf, format="PNG")
        buf.seek(0)
        upload = UploadFile(file=buf, filename="sample.png")
        resp = inspect_image(file=upload, category="part_a")
        assert resp.category == "part_a"
        assert resp.reliability.is_calibrated is True
    finally:
        routes.pipeline_instance = orig_pipeline
