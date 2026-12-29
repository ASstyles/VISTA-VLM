"""
V7.2 Centralized Training Engine Regression Tests.
==================================================
Verifies multi-epoch training, loss tracking, early stopping,
best-checkpoint selection (strictly from val_loader, never test),
resume-from-checkpoint, gradient norm logging, and convergence diagnostics.
"""

import os
import torch
from torch.utils.data import DataLoader, Dataset
import numpy as np

from vista_vlm.models.vista_model import VISTAAnomalyModel
from vista_vlm.training.trainer import (
    TrainerConfig,
    VISTATrainer,
    diagnose_training_history,
    save_training_curves,
)


class _TinyDummyDataset(Dataset):
    """Lightweight deterministic dataset for fast unit tests."""
    def __init__(self, n: int = 4, image_size: int = 112, with_anomaly: bool = False):
        self.n = n
        self.image_size = image_size
        self.with_anomaly = with_anomaly
        g = torch.Generator().manual_seed(123 if not with_anomaly else 456)
        self.images = torch.rand(n, 3, image_size, image_size, generator=g)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        img = self.images[idx].clone()
        mask = torch.zeros(1, self.image_size, self.image_size)
        label = torch.tensor(0.0, dtype=torch.float32)
        if self.with_anomaly and idx % 2 == 1:
            # Bright square defect
            s = self.image_size // 4
            e = s + self.image_size // 4
            img[:, s:e, s:e] = 3.0
            mask[:, s:e, s:e] = 1.0
            label = torch.tensor(1.0, dtype=torch.float32)
        return {"image": img, "mask": mask, "label": label}


def _small_model(image_size: int = 112) -> VISTAAnomalyModel:
    return VISTAAnomalyModel(
        backbone_name="dinov2_vits14",
        embed_dim=384,
        out_indices=[4, 8, 12],
        proj_dim=64,
        image_size=image_size,
        coreset_max_patches=64,
        category="tiny_test",
        pretrained=False,
    )


def test_multi_epoch_training_tracks_history_and_saves_best(tmp_path):
    img_sz = 112
    train_loader = DataLoader(_TinyDummyDataset(4, img_sz, False), batch_size=2, shuffle=False)
    val_loader = DataLoader(_TinyDummyDataset(4, img_sz, True), batch_size=2, shuffle=False)
    model = _small_model(img_sz)

    cfg = TrainerConfig(
        epochs=4,
        batch_size=2,
        lr=1e-3,
        scheduler="cosine",
        max_grad_norm=2.0,
        seed=42,
        early_stopping_patience=10,
        selection_metric="val_loss",
        memory_max_patches=64,
        image_size=img_sz,
        device="cpu",
        checkpoint_dir=str(tmp_path),
        checkpoint_name="best.pth",
        compute_aupro_during_val=False,
    )
    trainer = VISTATrainer(cfg)
    result = trainer.fit(model, train_loader=train_loader, val_loader=val_loader, category="tiny_test")

    assert result.total_epochs_run == 4
    assert 1 <= result.best_epoch <= 4
    assert len(result.history) == 4
    assert os.path.exists(result.best_checkpoint_path)
    assert len(result.best_checkpoint_sha256) == 64

    # Check every epoch logs required telemetry
    for h in result.history:
        for key in ("epoch", "train_loss", "val_loss", "lr", "grad_norm_mean", "grad_norm_max", "duration_s"):
            assert key in h
        assert np.isfinite(h["train_loss"])
        assert np.isfinite(h["val_loss"])

    # Best epoch must match minimum val_loss recorded
    best_by_loss = min(result.history, key=lambda r: r["val_loss"])
    assert result.best_selection_metric == best_by_loss["val_loss"]

    # Curve rendering works cleanly
    curve_path = str(tmp_path / "curves.png")
    out = save_training_curves(result.history, curve_path, title="Unit Test")
    assert out == curve_path and os.path.exists(curve_path)


def test_early_stopping_and_resume_from_checkpoint(tmp_path):
    img_sz = 112
    train_loader = DataLoader(_TinyDummyDataset(2, img_sz, False), batch_size=2, shuffle=False)
    val_loader = DataLoader(_TinyDummyDataset(2, img_sz, True), batch_size=2, shuffle=False)
    model = _small_model(img_sz)

    cfg = TrainerConfig(
        epochs=6,
        batch_size=2,
        lr=1e-4,
        scheduler="step",
        early_stopping_patience=1,
        early_stopping_min_delta=100.0,  # forces early stop after patience epoch
        selection_metric="val_loss",
        memory_max_patches=32,
        image_size=img_sz,
        device="cpu",
        checkpoint_dir=str(tmp_path),
        checkpoint_name="es.pth",
        compute_aupro_during_val=False,
    )
    res = VISTATrainer(cfg).fit(model, train_loader=train_loader, val_loader=val_loader)
    assert res.early_stopped is True
    assert res.total_epochs_run == 2  # epoch 1 saves best, epoch 2 fails huge min_delta -> stop

    # Resume from saved best checkpoint to epoch 3
    cfg_resume = TrainerConfig(
        epochs=3,
        batch_size=2,
        lr=1e-4,
        scheduler="step",
        early_stopping_patience=10,
        selection_metric="val_loss",
        memory_max_patches=32,
        image_size=img_sz,
        device="cpu",
        checkpoint_dir=str(tmp_path),
        checkpoint_name="resumed.pth",
        compute_aupro_during_val=False,
        resume_from=res.best_checkpoint_path,
    )
    model2 = _small_model(img_sz)
    res2 = VISTATrainer(cfg_resume).fit(model2, train_loader=train_loader, val_loader=val_loader)
    assert res2.total_epochs_run >= 2
    assert os.path.exists(res2.best_checkpoint_path)


def test_diagnostics_flags_anomalies():
    # Insufficient epochs
    d1 = diagnose_training_history([{"epoch": 1, "train_loss": 1.0, "val_loss": 1.0, "grad_norm_max": 0.5}])
    assert d1["converged_evidence"] is False
    assert any("INSUFFICIENT_EPOCHS" in w for w in d1["warnings"])

    # Overfitting + gradient explosion
    d2 = diagnose_training_history([
        {"epoch": 1, "train_loss": 1.0, "val_loss": 0.9, "grad_norm_max": 1.0},
        {"epoch": 2, "train_loss": 0.6, "val_loss": 0.7, "grad_norm_max": 60.0},
        {"epoch": 3, "train_loss": 0.3, "val_loss": 1.1, "grad_norm_max": 2.0},
    ])
    assert d2["gradient_explosion"] is True
    assert d2["overfitting_flag"] is True
    assert d2["validation_degradation_flag"] is True
    assert d2["converged_evidence"] is False

    # Healthy converged run
    d3 = diagnose_training_history([
        {"epoch": 1, "train_loss": 1.2, "val_loss": 1.1, "grad_norm_max": 2.0},
        {"epoch": 2, "train_loss": 0.8, "val_loss": 0.8, "grad_norm_max": 1.5},
        {"epoch": 3, "train_loss": 0.62, "val_loss": 0.65, "grad_norm_max": 1.0},
        {"epoch": 4, "train_loss": 0.60, "val_loss": 0.64, "grad_norm_max": 0.8},
        {"epoch": 5, "train_loss": 0.59, "val_loss": 0.64, "grad_norm_max": 0.7},
    ])
    assert d3["converged_evidence"] is True
    assert d3["unstable_loss"] is False
