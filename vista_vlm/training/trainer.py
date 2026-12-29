"""
VISTA-VLM Centralized Multi-Epoch Training Engine (V7.2).
=========================================================
Replaces duplicated one-epoch training loops across qualification, calibration,
and multi-seed scripts with a single reproducible, monitored training lifecycle.

Strict Scientific Guarantees:
  1. Memory-first initialization: fits nominal reference memory bank on normal
     training samples BEFORE optimizing fusion/decoder/head parameters so
     training and inference share identical unified scoring formulations.
  2. Independent model selection: evaluates ONLY on `val_loader` (val_selection),
     NEVER on the final test partition.
  3. Best-checkpoint restoration: saves atomically whenever selection metric
     improves and restores the best checkpoint at completion.
  4. Early stopping, LR scheduling, gradient clipping, optional AMP (CUDA),
     deterministic seeding, and resume-from-checkpoint support.
  5. Full per-epoch diagnostics: loss components, validation loss, image AUROC,
     pixel AUROC, AUPRO, IoU, Dice, false-pass counts, LR, gradient norms,
     epoch duration, and peak GPU memory.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from vista_vlm.data.synthetic import SyntheticAnomalyGenerator
from vista_vlm.data.transforms import VISTATransform, denormalize_image
from vista_vlm.evaluation.metrics import compute_image_metrics, compute_pixel_metrics
from vista_vlm.models.vista_model import VISTAAnomalyModel
from vista_vlm.utils.logger import setup_logger

logger = setup_logger("vista_vlm.training")


def set_deterministic_seed(seed: int) -> None:
    """Seeds Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TrainerConfig:
    """Configuration for centralized VISTA-VLM training."""
    epochs: int = 10
    batch_size: int = 4
    lr: float = 1e-4
    backbone_lr: float = 1e-5
    unfreeze_last_n_blocks: int = 0
    grad_accum_steps: int = 1
    weight_decay: float = 1e-4
    optimizer: str = "adamw"  # "adamw", "adam", "sgd"
    scheduler: str = "cosine"  # "cosine", "step", "plateau", "none"
    scheduler_step_size: int = 5
    scheduler_gamma: float = 0.5
    max_grad_norm: float = 5.0
    use_amp: bool = True
    seed: int = 42
    early_stopping_patience: int = 5
    early_stopping_min_delta: float = 1e-4
    selection_metric: str = "val_loss"  # "val_loss", "image_auroc", "composite"
    anomaly_prob: float = 0.5
    memory_max_patches: int = 1500
    image_size: int = 518
    device: str = "auto"
    checkpoint_dir: str = "checkpoints"
    checkpoint_name: str = "vista_best.pth"
    compute_aupro_during_val: bool = True
    resume_from: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def config_hash(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


@dataclass
class TrainingResult:
    """Structured output returned by VISTATrainer.fit()."""
    best_epoch: int
    total_epochs_run: int
    early_stopped: bool
    best_selection_metric: float
    selection_metric_name: str
    best_checkpoint_path: str
    best_checkpoint_sha256: str
    total_duration_s: float
    peak_gpu_memory_mb: Optional[float]
    config_sha256: str
    history: List[Dict[str, Any]] = field(default_factory=list)
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _metric_is_higher_better(name: str) -> bool:
    return name != "val_loss"


def _compute_grad_norm(parameters: List[torch.nn.Parameter]) -> float:
    total_sq = 0.0
    for p in parameters:
        if p.grad is not None:
            param_norm = float(p.grad.detach().data.norm(2).item())
            if math.isfinite(param_norm):
                total_sq += param_norm * param_norm
    return math.sqrt(total_sq)


def _build_optimizer(
    params: Any,
    cfg: TrainerConfig
) -> torch.optim.Optimizer:
    opt_name = cfg.optimizer.lower()
    if opt_name == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if opt_name == "adam":
        return torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if opt_name == "sgd":
        return torch.optim.SGD(params, lr=cfg.lr, momentum=0.9, weight_decay=cfg.weight_decay)
    raise ValueError(f"Unsupported optimizer '{cfg.optimizer}'. Choose from: adamw, adam, sgd.")


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: TrainerConfig
) -> Optional[Any]:
    sched_name = cfg.scheduler.lower()
    if sched_name == "none":
        return None
    if sched_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, cfg.epochs), eta_min=cfg.lr * 0.01
        )
    if sched_name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=max(1, cfg.scheduler_step_size), gamma=cfg.scheduler_gamma
        )
    if sched_name == "plateau":
        mode = "max" if _metric_is_higher_better(cfg.selection_metric) else "min"
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode=mode, factor=cfg.scheduler_gamma, patience=max(1, cfg.early_stopping_patience // 2)
        )
    raise ValueError(f"Unsupported scheduler '{cfg.scheduler}'. Choose from: cosine, step, plateau, none.")


def diagnose_training_history(history: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Analyzes training curves to flag convergence issues honestly.
    Never claims convergence solely because max_epochs was reached.
    """
    if not history:
        return {"status": "NO_HISTORY", "warnings": ["No epochs recorded."], "converged_evidence": False}

    warnings: List[str] = []
    train_losses = [float(h["train_loss"]) for h in history if h.get("train_loss") is not None]
    val_losses = [float(h["val_loss"]) for h in history if h.get("val_loss") is not None]
    grad_norms = [float(h["grad_norm_max"]) for h in history if h.get("grad_norm_max") is not None]

    # Non-finite / unstable loss
    unstable_loss = any(not math.isfinite(l) for l in train_losses) or any(not math.isfinite(l) for l in val_losses)
    if unstable_loss:
        warnings.append("UNSTABLE_LOSS: Non-finite loss encountered during training.")

    # Gradient explosion or vanishing
    grad_explosion = any(g > 50.0 or not math.isfinite(g) for g in grad_norms)
    vanishing_grads = bool(grad_norms) and all(g < 1e-6 for g in grad_norms)
    if grad_explosion:
        warnings.append(f"GRADIENT_EXPLOSION: Peak gradient norm reached {max(grad_norms):.2f}.")
    if vanishing_grads:
        warnings.append("VANISHING_GRADIENTS: All epoch max gradient norms < 1e-6.")

    # Train loss trend
    loss_delta = None
    underfitting = False
    if len(train_losses) >= 2 and train_losses[0] > 0:
        loss_delta = (train_losses[-1] - train_losses[0]) / train_losses[0]
        if loss_delta > -0.02:
            underfitting = True
            warnings.append(f"POSSIBLE_UNDERFITTING: Train loss changed by only {loss_delta:.2%} from first to last epoch.")

    # Overfitting / validation degradation
    overfitting = False
    val_degradation = False
    if len(val_losses) >= 3:
        best_val_idx = int(np.argmin(val_losses))
        if best_val_idx < len(val_losses) - 1:
            rebound = (val_losses[-1] - val_losses[best_val_idx]) / max(1e-6, abs(val_losses[best_val_idx]))
            if rebound > 0.15:
                val_degradation = True
                warnings.append(f"VALIDATION_DEGRADATION: Final val_loss is {rebound:.1%} worse than best epoch {best_val_idx + 1}.")
        if len(train_losses) == len(val_losses):
            if train_losses[-1] < train_losses[best_val_idx] * 0.90 and val_losses[-1] > val_losses[best_val_idx] * 1.10:
                overfitting = True
                warnings.append("POSSIBLE_OVERFITTING: Train loss kept falling while validation loss rose >10%.")

    # Synthetic anomaly overfitting check: near-zero train loss with poor real val AUROC
    val_aurocs = [h["val_image_auroc"] for h in history if h.get("val_image_auroc") is not None]
    synthetic_overfit = False
    if train_losses and val_aurocs and train_losses[-1] < 0.05 and val_aurocs[-1] < 0.80:
        synthetic_overfit = True
        warnings.append("SYNTHETIC_ANOMALY_OVERFITTING: Very low synthetic train loss with weak validation AUROC.")

    # Convergence evidence: at least 2 epochs, finite losses, loss decreased or val plateaued cleanly
    tail_stable = False
    if len(train_losses) >= 3:
        tail = train_losses[-3:]
        tail_rel_range = (max(tail) - min(tail)) / max(1e-6, abs(np.mean(tail)))
        tail_stable = bool(tail_rel_range < 0.10)

    converged_evidence = bool(
        len(history) >= 3
        and not unstable_loss
        and not grad_explosion
        and not vanishing_grads
        and (loss_delta is not None and loss_delta < -0.02)
        and tail_stable
    )

    if len(history) < 3:
        warnings.append(f"INSUFFICIENT_EPOCHS: Only {len(history)} epoch(s) executed; cannot establish convergence.")

    return {
        "epochs_analyzed": len(history),
        "train_loss_start": round(train_losses[0], 5) if train_losses else None,
        "train_loss_end": round(train_losses[-1], 5) if train_losses else None,
        "train_loss_min": round(min(train_losses), 5) if train_losses else None,
        "val_loss_best": round(min(val_losses), 5) if val_losses else None,
        "best_val_epoch": int(np.argmin(val_losses)) + 1 if val_losses else None,
        "train_loss_relative_change": round(loss_delta, 4) if loss_delta is not None else None,
        "unstable_loss": unstable_loss,
        "gradient_explosion": grad_explosion,
        "vanishing_gradients": vanishing_grads,
        "underfitting_flag": underfitting,
        "overfitting_flag": overfitting,
        "validation_degradation_flag": val_degradation,
        "synthetic_anomaly_overfitting_flag": synthetic_overfit,
        "tail_loss_stable": tail_stable,
        "converged_evidence": converged_evidence,
        "warnings": warnings,
    }


def save_training_curves(
    history: List[Dict[str, Any]],
    save_path: str,
    title: str = "VISTA-VLM Training Convergence"
) -> Optional[str]:
    """Renders training loss, validation loss, LR, and gradient-norm curves to PNG."""
    if not history:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    grad_norms = [h["grad_norm_mean"] for h in history]
    lrs = [h["lr"] for h in history]
    val_auroc = [h.get("val_image_auroc") for h in history]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    fig.suptitle(title, fontsize=12)

    axes[0, 0].plot(epochs, train_loss, marker="o", label="Train Loss")
    if any(v is not None for v in val_loss):
        axes[0, 0].plot(epochs, [v if v is not None else np.nan for v in val_loss], marker="s", label="Val Loss")
    axes[0, 0].set_title("Loss Curves")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    if any(v is not None for v in val_auroc):
        axes[0, 1].plot(epochs, [v if v is not None else np.nan for v in val_auroc], marker="o", color="tab:green", label="Val Image AUROC")
        val_pix = [h.get("val_pixel_auroc") for h in history]
        if any(v is not None for v in val_pix):
            axes[0, 1].plot(epochs, [v if v is not None else np.nan for v in val_pix], marker="^", color="tab:orange", label="Val Pixel AUROC")
        axes[0, 1].set_ylim(0.0, 1.05)
        axes[0, 1].legend()
    axes[0, 1].set_title("Validation Metrics")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(epochs, grad_norms, marker="o", color="tab:red")
    axes[1, 0].set_title("Mean Gradient Norm")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("L2 Norm")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(epochs, lrs, marker="o", color="tab:purple")
    axes[1, 1].set_title("Learning Rate Schedule")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("LR")
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    parent = os.path.dirname(save_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    plt.savefig(save_path, dpi=140)
    plt.close(fig)
    return save_path


class VISTATrainer:
    """
    Shared VISTA-VLM Training Engine.
    All qualification runs, calibration scripts, and multi-seed suites delegate here.
    """
    def __init__(self, config: Optional[TrainerConfig] = None):
        self.cfg = config or TrainerConfig()
        if self.cfg.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = self.cfg.device
        self.amp_enabled = bool(self.cfg.use_amp and self.device.startswith("cuda") and torch.cuda.is_available())

    def _prepare_synthetic_batch(
        self,
        batch: Dict[str, Any],
        synthetic_gen: SyntheticAnomalyGenerator,
        transform: VISTATransform
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        images_norm = batch["image"]
        B = images_norm.shape[0]
        aug_imgs, t_masks, t_labels = [], [], []
        for b in range(B):
            img_uint8 = denormalize_image(images_norm[b])
            src_uint8 = denormalize_image(images_norm[(b + 1) % B]) if B > 1 else None
            pert_img, gt_mask, is_anom = synthetic_gen(img_uint8, source_image=src_uint8)
            img_t, mask_t = transform(pert_img, gt_mask)
            aug_imgs.append(img_t.unsqueeze(0))
            t_masks.append(mask_t.unsqueeze(0))
            t_labels.append(1.0 if is_anom else 0.0)
        batch_x = torch.cat(aug_imgs, dim=0).to(self.device)
        batch_mask = torch.cat(t_masks, dim=0).to(self.device)
        batch_label = torch.tensor(t_labels, dtype=torch.float32, device=self.device)
        return batch_x, batch_mask, batch_label

    def _train_one_epoch(
        self,
        model: VISTAAnomalyModel,
        train_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scaler: Optional[torch.amp.GradScaler],
        synthetic_gen: SyntheticAnomalyGenerator,
        transform: VISTATransform,
        trainable_params: List[torch.nn.Parameter],
    ) -> Dict[str, float]:
        # Keep frozen backbone strictly in eval mode (and avoid triggering HF 5.x kernelize on .train())
        if not any(p.requires_grad for p in model.encoder.parameters()):
            model.train(True)
            model.encoder.eval()
        else:
            model.train(True)
        total_loss = 0.0
        total_seg = 0.0
        total_img = 0.0
        grad_norms: List[float] = []
        n_batches = 0
        accum = max(1, int(self.cfg.grad_accum_steps))
        optimizer.zero_grad(set_to_none=True)

        for step_idx, batch in enumerate(train_loader):
            batch_x, batch_mask, batch_label = self._prepare_synthetic_batch(batch, synthetic_gen, transform)
            is_accum_step = ((step_idx + 1) % accum == 0) or ((step_idx + 1) == len(train_loader))

            if self.amp_enabled and scaler is not None:
                with torch.amp.autocast(device_type="cuda"):
                    pred = model(batch_x, return_aux=True)
                    loss_dict = model.compute_loss(pred, batch_mask, batch_label)
                    loss = loss_dict["loss_total"]
                scaler.scale(loss / accum).backward()
                if is_accum_step:
                    scaler.unscale_(optimizer)
                    if self.cfg.max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(trainable_params, self.cfg.max_grad_norm)
                    grad_norms.append(_compute_grad_norm(trainable_params))
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
            else:
                pred = model(batch_x, return_aux=True)
                loss_dict = model.compute_loss(pred, batch_mask, batch_label)
                loss = loss_dict["loss_total"]
                (loss / accum).backward()
                if is_accum_step:
                    if self.cfg.max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(trainable_params, self.cfg.max_grad_norm)
                    grad_norms.append(_compute_grad_norm(trainable_params))
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

            total_loss += float(loss.item())
            total_seg += float(loss_dict["loss_seg"].item())
            total_img += float(loss_dict["loss_image"].item())
            n_batches += 1

        denom = max(1, n_batches)
        return {
            "train_loss": total_loss / denom,
            "train_loss_seg": total_seg / denom,
            "train_loss_image": total_img / denom,
            "grad_norm_mean": float(np.mean(grad_norms)) if grad_norms else 0.0,
            "grad_norm_max": float(np.max(grad_norms)) if grad_norms else 0.0,
        }

    def _validate(
        self,
        model: VISTAAnomalyModel,
        val_loader: Optional[DataLoader],
        val_synthetic_gen: Optional[SyntheticAnomalyGenerator] = None,
        transform: Optional[VISTATransform] = None,
    ) -> Dict[str, Any]:
        """
        Evaluates strictly on the independent model-selection partition (val_loader).
        If val_loader contains only normal samples (e.g. a normal carve-out), computes
        deterministic synthetic-perturbation validation loss so model selection still works
        without touching test data.
        """
        if val_loader is None or len(val_loader.dataset) == 0:
            return {
                "val_loss": None,
                "val_image_auroc": None,
                "val_pixel_auroc": None,
                "val_aupro": None,
                "val_iou": None,
                "val_dice": None,
                "val_false_passes": None,
                "val_defective_count": 0,
            }

        model.eval()
        total_loss = 0.0
        n_batches = 0
        y_true: List[float] = []
        y_scores: List[float] = []
        y_masks: List[np.ndarray] = []
        y_maps: List[np.ndarray] = []

        # Determine if val_loader already has both classes
        with torch.inference_mode():
            for batch in val_loader:
                x = batch["image"].to(self.device)
                masks = batch["mask"].to(self.device)
                labels = batch["label"].to(self.device)

                if val_synthetic_gen is not None and transform is not None and float(labels.sum().item()) == 0.0:
                    # Normal-only validation partition: deterministic synthetic eval for loss tracking
                    x, masks, labels = self._prepare_synthetic_batch(batch, val_synthetic_gen, transform)

                pred = model(x, return_aux=True)
                loss_dict = model.compute_loss(pred, masks, labels)
                total_loss += float(loss_dict["loss_total"].item())
                n_batches += 1

                y_true.extend(labels.cpu().numpy().tolist())
                y_scores.extend(pred["image_score"].cpu().numpy().tolist())
                y_masks.append(masks.squeeze(1).cpu().numpy())
                y_maps.append(pred["anomaly_map"].squeeze(1).cpu().numpy())

        y_true_arr = np.asarray(y_true, dtype=int)
        y_scores_arr = np.asarray(y_scores, dtype=float)
        y_masks_arr = np.concatenate(y_masks, axis=0)
        y_maps_arr = np.concatenate(y_maps, axis=0)

        has_both_classes = len(np.unique(y_true_arr)) > 1
        img_auroc = None
        val_fp = None
        if has_both_classes:
            img_m = compute_image_metrics(y_true_arr, y_scores_arr)
            img_auroc = float(img_m["auroc"])
            t = img_m["threshold"]
            val_fp = int(np.sum((y_scores_arr <= t) & (y_true_arr == 1)))

        pix_auroc = None
        aupro = None
        iou = None
        dice = None
        if len(np.unique((y_masks_arr > 0.5).astype(int))) > 1:
            if self.cfg.compute_aupro_during_val:
                pix_m = compute_pixel_metrics(y_masks_arr, y_maps_arr)
                pix_auroc = float(pix_m["pixel_auroc"])
                aupro = float(pix_m["aupro"])
                iou = float(pix_m["iou"])
                dice = float(pix_m["dice"])
            else:
                from sklearn.metrics import roc_auc_score
                pix_auroc = float(roc_auc_score((y_masks_arr.reshape(-1) > 0.5).astype(int), y_maps_arr.reshape(-1)))

        return {
            "val_loss": total_loss / max(1, n_batches),
            "val_image_auroc": img_auroc,
            "val_pixel_auroc": pix_auroc,
            "val_aupro": aupro,
            "val_iou": iou,
            "val_dice": dice,
            "val_false_passes": val_fp,
            "val_defective_count": int(np.sum(y_true_arr == 1)),
        }

    def _selection_score(self, metrics: Dict[str, Any]) -> float:
        name = self.cfg.selection_metric
        if name == "val_loss":
            v = metrics.get("val_loss")
            return float(v) if v is not None else float(metrics.get("train_loss", float("inf")))
        if name == "image_auroc":
            v = metrics.get("val_image_auroc")
            return float(v) if v is not None else 0.0
        # composite: average available Image AUROC, Pixel AUROC, AUPRO
        parts = [metrics.get("val_image_auroc"), metrics.get("val_pixel_auroc"), metrics.get("val_aupro")]
        valid = [float(p) for p in parts if p is not None]
        return float(np.mean(valid)) if valid else 0.0

    def fit(
        self,
        model: VISTAAnomalyModel,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        fit_memory_first: bool = True,
        category: Optional[str] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> TrainingResult:
        """
        Executes full memory-first multi-epoch training with early stopping
        and best-checkpoint selection strictly from `val_loader`.
        """
        set_deterministic_seed(self.cfg.seed)
        model = model.to(self.device)
        target_cat = category or model.category

        # Step 1: Fit nominal memory bank FIRST (Approach A) unless already fitted or explicitly disabled
        if fit_memory_first and not model.nominal_memory.is_fitted:
            model.fit_memory_bank(
                train_loader,
                device=self.device,
                max_patches=self.cfg.memory_max_patches,
                category=target_cat
            )

        # Optional controlled partial unfreezing of last N backbone blocks (default: 0 = frozen)
        if self.cfg.unfreeze_last_n_blocks > 0 and hasattr(model.encoder, "unfreeze_last_n_blocks"):
            n_unfrozen = model.encoder.unfreeze_last_n_blocks(self.cfg.unfreeze_last_n_blocks)
            logger.info(
                f"Unfroze last {self.cfg.unfreeze_last_n_blocks} backbone block(s) "
                f"({n_unfrozen:,} params) at lr={self.cfg.backbone_lr:.2e}"
            )

        encoder_param_ids = {id(p) for p in model.encoder.parameters()}
        backbone_params = [p for p in model.encoder.parameters() if p.requires_grad]
        head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in encoder_param_ids]
        trainable_params = backbone_params + head_params

        param_groups: Any = [{"params": head_params, "lr": self.cfg.lr}]
        if backbone_params:
            param_groups.append({"params": backbone_params, "lr": self.cfg.backbone_lr})

        optimizer = _build_optimizer(param_groups, self.cfg)
        scheduler = _build_scheduler(optimizer, self.cfg)
        scaler = torch.amp.GradScaler("cuda") if self.amp_enabled else None

        synthetic_gen = SyntheticAnomalyGenerator(anomaly_prob=self.cfg.anomaly_prob, seed=self.cfg.seed)
        val_transform = VISTATransform(image_size=self.cfg.image_size, is_training=False)
        train_transform = VISTATransform(image_size=self.cfg.image_size, is_training=True)

        start_epoch = 1
        history: List[Dict[str, Any]] = []
        higher_is_better = _metric_is_higher_better(self.cfg.selection_metric)
        best_metric = -float("inf") if higher_is_better else float("inf")
        best_epoch = 0
        best_ckpt_hash = ""
        epochs_without_improve = 0
        early_stopped = False

        os.makedirs(self.cfg.checkpoint_dir, exist_ok=True)
        best_ckpt_path = os.path.join(self.cfg.checkpoint_dir, self.cfg.checkpoint_name)

        # Resume from checkpoint if requested
        if self.cfg.resume_from and os.path.exists(self.cfg.resume_from):
            ckpt = torch.load(self.cfg.resume_from, map_location=self.device)
            model.load_checkpoint(self.cfg.resume_from, device=self.device, strict=False)
            if ckpt.get("optimizer_state_dict") is not None:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            start_epoch = int(ckpt.get("epoch") or 0) + 1
            meta = ckpt.get("metadata", {})
            history = list(meta.get("training_history", []))
            if meta.get("best_selection_metric") is not None:
                best_metric = float(meta["best_selection_metric"])
                best_epoch = int(meta.get("best_epoch", start_epoch - 1))
            logger.info(f"Resumed training from {self.cfg.resume_from} at epoch {start_epoch}")

        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        t_total_start = time.perf_counter()

        for epoch in range(start_epoch, self.cfg.epochs + 1):
            t_ep_start = time.perf_counter()
            current_lr = float(optimizer.param_groups[0]["lr"])

            train_stats = self._train_one_epoch(
                model=model,
                train_loader=train_loader,
                optimizer=optimizer,
                scaler=scaler,
                synthetic_gen=synthetic_gen,
                transform=train_transform,
                trainable_params=trainable_params,
            )

            # Deterministic synthetic generator per validation pass if val_loader is normal-only
            val_synth = SyntheticAnomalyGenerator(anomaly_prob=0.5, seed=self.cfg.seed + 9999)
            val_stats = self._validate(
                model=model,
                val_loader=val_loader,
                val_synthetic_gen=val_synth,
                transform=val_transform,
            )

            combined = {**train_stats, **val_stats}
            sel_val = self._selection_score(combined)

            if scheduler is not None:
                if self.cfg.scheduler.lower() == "plateau":
                    scheduler.step(sel_val)
                else:
                    scheduler.step()

            ep_duration = round(time.perf_counter() - t_ep_start, 3)

            improved = (
                sel_val > best_metric + self.cfg.early_stopping_min_delta
                if higher_is_better
                else sel_val < best_metric - self.cfg.early_stopping_min_delta
            )

            record = {
                "epoch": epoch,
                "train_loss": round(train_stats["train_loss"], 6),
                "train_loss_seg": round(train_stats["train_loss_seg"], 6),
                "train_loss_image": round(train_stats["train_loss_image"], 6),
                "val_loss": round(val_stats["val_loss"], 6) if val_stats["val_loss"] is not None else None,
                "val_image_auroc": round(val_stats["val_image_auroc"], 4) if val_stats["val_image_auroc"] is not None else None,
                "val_pixel_auroc": round(val_stats["val_pixel_auroc"], 4) if val_stats["val_pixel_auroc"] is not None else None,
                "val_aupro": round(val_stats["val_aupro"], 4) if val_stats["val_aupro"] is not None else None,
                "val_iou": round(val_stats["val_iou"], 4) if val_stats["val_iou"] is not None else None,
                "val_dice": round(val_stats["val_dice"], 4) if val_stats["val_dice"] is not None else None,
                "val_false_passes": val_stats["val_false_passes"],
                "val_defective_count": val_stats["val_defective_count"],
                "selection_metric": round(sel_val, 6),
                "lr": round(current_lr, 8),
                "grad_norm_mean": round(train_stats["grad_norm_mean"], 4),
                "grad_norm_max": round(train_stats["grad_norm_max"], 4),
                "duration_s": ep_duration,
                "is_best": bool(improved),
            }
            history.append(record)

            if improved:
                best_metric = sel_val
                best_epoch = epoch
                epochs_without_improve = 0
                meta = dict(extra_metadata or {})
                meta.update({
                    "category": target_cat,
                    "seed": self.cfg.seed,
                    "best_epoch": best_epoch,
                    "best_selection_metric": best_metric,
                    "selection_metric_name": self.cfg.selection_metric,
                    "trainer_config_sha256": self.cfg.config_hash(),
                    "training_history": history,
                })
                best_ckpt_hash = model.save_checkpoint(
                    best_ckpt_path,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    extra_metadata=meta,
                )
            else:
                epochs_without_improve += 1

            logger.info(
                f"[{target_cat}] Epoch {epoch}/{self.cfg.epochs} | "
                f"train_loss={record['train_loss']:.4f} | "
                f"val_loss={record['val_loss'] if record['val_loss'] is not None else 'n/a'} | "
                f"val_auroc={record['val_image_auroc'] if record['val_image_auroc'] is not None else 'n/a'} | "
                f"lr={current_lr:.2e} | grad={record['grad_norm_mean']:.3f} | "
                f"{ep_duration:.2f}s{' *BEST*' if improved else ''}"
            )

            if self.cfg.early_stopping_patience > 0 and epochs_without_improve >= self.cfg.early_stopping_patience:
                early_stopped = True
                logger.info(
                    f"[{target_cat}] Early stopping triggered at epoch {epoch} "
                    f"(no improvement for {epochs_without_improve} epochs; best epoch={best_epoch})."
                )
                break

        total_duration = round(time.perf_counter() - t_total_start, 3)
        peak_gpu_mb = None
        if self.device.startswith("cuda") and torch.cuda.is_available():
            peak_gpu_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

        # Ensure best checkpoint is restored in memory before returning
        if os.path.exists(best_ckpt_path) and best_epoch > 0:
            model.load_checkpoint(best_ckpt_path, device=self.device, strict=False)
        else:
            best_ckpt_hash = model.save_checkpoint(
                best_ckpt_path,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=len(history),
                extra_metadata=extra_metadata,
            )

        diagnostics = diagnose_training_history(history)
        return TrainingResult(
            best_epoch=best_epoch or len(history),
            total_epochs_run=len(history),
            early_stopped=early_stopped,
            best_selection_metric=round(float(best_metric), 6) if math.isfinite(best_metric) else 0.0,
            selection_metric_name=self.cfg.selection_metric,
            best_checkpoint_path=best_ckpt_path,
            best_checkpoint_sha256=best_ckpt_hash,
            total_duration_s=total_duration,
            peak_gpu_memory_mb=peak_gpu_mb,
            config_sha256=self.cfg.config_hash(),
            history=history,
            diagnostics=diagnostics,
        )
