"""
Training engine for baseline and CRISP methods.

This module orchestrates:
- dataloaders,
- backbone and projector forward passes,
- teacher execution,
- boundary and target construction,
- detached projection solving,
- loss computation,
- optimization and checkpointing.

The trainer is designed to keep high-level control flow explicit and debuggable.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import random
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from crisp.data.bwcr_views import (
    BWCRAugmentationContract,
    BWCRSourceViewPair,
    bwcr_validity_intersection,
    inverse_align_bwcr_tensor,
    sample_bwcr_pair,
)
from crisp.engine.checkpointing import save_checkpoint
from crisp.modules.boundary import compute_boundary_weight
from crisp.modules.bwcr_consistency import (
    bwcr_consistency_loss,
    native_bwcr_boundary_field,
)
from crisp.modules.bwcr_control import resolve_bwcr_control
from crisp.modules.calibration import calibrate_logits_with_alpha
from crisp.modules.losses import (
    baseline_bce_dice_loss,
    crisp_amortization_loss,
    crisp_task_loss,
    crisp_total_loss,
    pranet_native_side_losses,
)
from crisp.modules.margin_label_smoothing import (
    margin_label_smoothing_penalty,
    resolve_margin_label_smoothing_control,
)
from crisp.models.pranet import PraNet
from crisp.modules.posterior_target import (
    clip_posterior_target,
    compute_boundary_posterior_target,
)
from crisp.modules.solver import solve_alpha_star
from crisp.modules.geometry_posterior import geometry_posterior
from crisp.modules.corruptions import corrupt_annotation, corrupt_teachers
from crisp.modules.losses import amortization_gap_diagnostics, masking_diagnostics
from crisp.modules.teacher_native_losses import build_teacher_native_loss
from crisp.modules.teacher_posterior import aggregate_teacher_posterior
from crisp.utils.logging import log_metrics
from crisp.utils.provenance import checkpoint_provenance, run_provenance

logger = logging.getLogger("crisp")

BOUNDARY_F1_WINDOW = 0.002
SELECTION_METRIC = "validation_boundary_f1_within_0.002_then_bece_then_dice_then_earliest_epoch"


@dataclass(frozen=True)
class _ValidationCandidate:
    epoch: int
    boundary_f1: float
    bece: float
    dice: float


@dataclass
class TrainStepOutput:
    """
    Structured output returned by one training step.

    Attributes
    ----------
    loss:
        Scalar tensor used for backpropagation.
    logs:
        Dictionary of scalar logging values.
    tensors:
        Optional dictionary of intermediate tensors for debugging.
    """

    loss: torch.Tensor
    logs: Dict[str, float]
    tensors: Optional[Dict[str, torch.Tensor]] = None


@dataclass(frozen=True)
class BWCRTrainingBatch:
    """Two keyed source views plus canonical tensors and replay records."""

    canonical_images: torch.Tensor
    canonical_masks: torch.Tensor
    view1_images: torch.Tensor
    view1_masks: torch.Tensor
    view2_images: torch.Tensor
    pairs: tuple[BWCRSourceViewPair, ...]


def _metadata_sequence(
    metadata: Dict[str, Any], key: str, batch_size: int
) -> tuple[str, ...]:
    values = metadata.get(key)
    if not isinstance(values, (list, tuple)) or len(values) != batch_size:
        raise ValueError(f"BWCR requires one stable {key} value per source sample.")
    if any(not isinstance(value, str) or not value for value in values):
        raise ValueError(f"BWCR requires non-empty string {key} values.")
    return tuple(values)


def prepare_bwcr_training_batch(
    batch: Dict[str, Any],
    *,
    contract: BWCRAugmentationContract,
    experiment_seed: int,
    epoch: int,
    device: torch.device,
) -> BWCRTrainingBatch:
    """Create the sole two stochastic views from canonical source tensors."""

    canonical_images = batch.get("canonical_image")
    canonical_masks = batch.get("canonical_mask")
    if not isinstance(canonical_images, torch.Tensor) or not isinstance(
        canonical_masks, torch.Tensor
    ):
        raise ValueError("BWCR requires canonical_image and canonical_mask tensors.")
    if canonical_images.ndim != 4 or canonical_masks.ndim != 4:
        raise ValueError("BWCR canonical tensors must have batched BCHW shapes.")
    if canonical_images.shape[0] != canonical_masks.shape[0]:
        raise ValueError("BWCR canonical image/mask batch sizes must match.")

    metadata = batch.get("meta")
    if not isinstance(metadata, dict):
        raise ValueError("BWCR requires collated source metadata.")
    batch_size = canonical_images.shape[0]
    dataset_names = _metadata_sequence(metadata, "dataset_name", batch_size)
    image_ids = _metadata_sequence(metadata, "image_id", batch_size)
    splits = _metadata_sequence(metadata, "split", batch_size)
    representations = _metadata_sequence(
        metadata, "source_representation", batch_size
    )
    if any(split != "train" for split in splits):
        raise ValueError("BWCR is restricted to source-training samples.")
    if any(value != "canonical_pre_stochastic" for value in representations):
        raise ValueError("BWCR refuses source tensors that may already be augmented.")

    canonical_images = canonical_images.to(device)
    canonical_masks = canonical_masks.to(device)
    pairs = tuple(
        sample_bwcr_pair(
            canonical_images[index],
            canonical_masks[index],
            contract,
            experiment_seed=experiment_seed,
            epoch=epoch,
            dataset_name=dataset_names[index],
            image_id=image_ids[index],
        )
        for index in range(batch_size)
    )
    return BWCRTrainingBatch(
        canonical_images=canonical_images,
        canonical_masks=canonical_masks,
        view1_images=torch.stack([pair.view_0.image for pair in pairs]),
        view1_masks=torch.stack([pair.view_0.mask for pair in pairs]),
        view2_images=torch.stack([pair.view_1.image for pair in pairs]),
        pairs=pairs,
    )


def _training_output_with_native_aux(
    final_loss: torch.Tensor,
    logs: Dict[str, float],
    native_aux: Optional[Dict[str, torch.Tensor]],
) -> TrainStepOutput:
    if native_aux is None:
        return TrainStepOutput(loss=final_loss, logs=logs)
    total = final_loss + native_aux["native_aux_loss"]
    logs["final_loss"] = final_loss.item()
    logs.update({key: value.item() for key, value in native_aux.items()})
    logs["loss"] = total.item()
    return TrainStepOutput(loss=total, logs=logs)


class Trainer:
    """
    High-level training engine.

    Responsibilities
    ----------------
    - initialize optimizer and scheduler,
    - run epoch loops,
    - dispatch method-specific branches,
    - handle checkpointing and validation,
    - expose hooks for experiment logging.

    Parameters
    ----------
    model:
        Student segmentation model.
    projector:
        Optional CRISP projector head.
    teacher_ensemble:
        Optional teacher ensemble used only during CRISP training.
    config:
        Experiment configuration.
    """

    def __init__(
        self,
        model: nn.Module,
        projector: Optional[nn.Module],
        teacher_ensemble: Optional[nn.Module],
        config: Dict[str, Any],
        run_record: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.model = model
        self.projector = projector
        self.teacher_ensemble = teacher_ensemble
        self.config = config
        self.run_record = run_record
        self.margin_label_smoothing = resolve_margin_label_smoothing_control(config)
        self.bwcr_control = resolve_bwcr_control(config)
        if self.margin_label_smoothing is not None:
            if projector is not None or teacher_ensemble is not None:
                raise ValueError(
                    "Margin Label Smoothing cannot receive a projector or teacher ensemble."
                )
        if self.bwcr_control is not None:
            if projector is not None or teacher_ensemble is not None:
                raise ValueError("BWCR cannot receive a projector or teacher ensemble.")

        # Determine device.
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.amp_device_type = "cuda" if self.device.type == "cuda" else "cpu"
        self.model.to(self.device)
        if self.projector is not None:
            self.projector.to(self.device)
        if self.teacher_ensemble is not None:
            self.teacher_ensemble.to(self.device)

        # Method flags.
        method = config.get("method", {})
        self.use_crisp = method.get("use_crisp", False)
        self.method_name = str(
            method.get("name") or ("crisp" if self.use_crisp else "baseline")
        )
        self.use_projector = method.get("use_projector", False)
        self.use_teachers = method.get("use_teachers", False)
        self.use_amortization_loss = method.get(
            "use_amortization_loss",
            self.use_crisp and self.use_projector,
        )
        self.target_mode = method.get(
            "target_mode",
            "boundary_posterior" if self.use_crisp else "hard_label",
        )
        self.use_boundary_weighted_task = method.get(
            "use_boundary_weighted_task",
            self.use_crisp,
        )
        self.use_identity_regularization = method.get(
            "use_identity_regularization",
            self.use_crisp and self.use_projector,
        )
        self.allow_self_ensemble_teacher = method.get(
            "allow_self_ensemble_teacher",
            False,
        )
        # CRISP v2 controls.
        # projector_grad_source decides which objectives update the projector:
        #   "task+amort" (full CRISP), "task" (beta=0 matched control, implicit
        #   optimization only), "amort" (explicit optimizer regression only:
        #   BCE and Dice see sg[alpha_hat]; the identity prior is kept).
        self.projector_grad_source = str(method.get("projector_grad_source", "task+amort"))
        if self.projector_grad_source not in {"task+amort", "task", "amort"}:
            raise ValueError(f"Unknown projector_grad_source '{self.projector_grad_source}'.")
        if self.projector_grad_source == "amort" and not self.use_amortization_loss:
            raise ValueError("projector_grad_source='amort' requires use_amortization_loss=true.")

        # Training config.
        train_cfg = config.get("training", {})
        self.seed = int(config.get("seed", 0))
        self.epochs = int(train_cfg.get("total_epochs", train_cfg.get("epochs", 100)))
        self.mixed_precision = train_cfg.get("mixed_precision", False)
        self.gradient_clip_norm = train_cfg.get("gradient_clip_norm", 0.0)
        # 'norm' (students) or 'value' (clip_gradient of the PraNet/UACANet/
        # Polyp-PVT code bases, used only by the teacher recipes T01/T02).
        self.gradient_clip_mode = str(train_cfg.get("gradient_clip_mode", "norm")).lower()
        if self.gradient_clip_mode not in {"norm", "value"}:
            raise ValueError(f"Unknown gradient_clip_mode {self.gradient_clip_mode!r}.")
        self.require_validation = bool(train_cfg.get("require_validation", False))
        self.optimizer_name = str(train_cfg.get("optimizer", "adamw")).lower()
        self.scheduler_name = str(train_cfg.get("scheduler", "cosine")).lower()
        self.scheduler_cfg = dict(train_cfg.get("scheduler_params", {}) or {})
        # Checkpoint selection considers only epochs >= selection_min_epoch
        # (1-based), identically for every arm. For CRISP arms an earlier
        # epoch would deploy a projector that has never been trained.
        self.selection_min_epoch = int(train_cfg.get("selection_min_epoch", 1))
        self.keep_selection_candidates = bool(train_cfg.get("keep_selection_candidates", False))
        self.max_nonfinite_steps = int(train_cfg.get("max_nonfinite_steps", 20))
        self.periodic_checkpoint_every = int(train_cfg.get("periodic_checkpoint_every", 0))
        # Rolling full state (weights, optimizer, scheduler, scaler, selection)
        # for resuming after a time limit or preemption; 0 disables it.
        self.last_checkpoint_every = int(train_cfg.get("last_checkpoint_every", 1))
        # Optimizer step every k micro-batches (loss averaged over them). T01
        # uses 2 x 16 for the original batch of 32 on a 16 GB GPU.
        self.grad_accum_steps = int(train_cfg.get("grad_accum_steps", 1))
        if self.grad_accum_steps < 1:
            raise ValueError("training.grad_accum_steps must be >= 1.")
        self._nonfinite_steps = 0
        self.log_amortization_gap = bool(
            config.get("crisp", {}).get("diagnostics", {}).get("amortization_gap", True)
        )
        teacher_training_cfg = config.get("teacher_training") or {}
        native_name = teacher_training_cfg.get("native_loss") if isinstance(teacher_training_cfg, dict) else None
        self.teacher_training_native_loss = (
            build_teacher_native_loss(str(native_name)) if native_name else None
        )

        # CRISP hyperparameters.
        crisp_cfg = config.get("crisp", {})
        proj_cfg = crisp_cfg.get("projection", {})
        self.lambda_value = proj_cfg.get("lambda", 1.0)
        self.mu_value = proj_cfg.get("mu", 0.25)
        self.beta_value = proj_cfg.get("beta", 0.35)
        self.eta_dice = proj_cfg.get("eta_dice", 0.50)
        self.alpha_min = proj_cfg.get("alpha_min", 0.50)
        self.alpha_max = proj_cfg.get("alpha_max", 1.75)
        self.eps_target = proj_cfg.get("eps_target", 1e-3)
        self.zeta = proj_cfg.get("zeta", 0.10)
        self.zmax = proj_cfg.get("zmax", 8.0)

        # Boundary config.
        bnd_cfg = crisp_cfg.get("boundary", {})
        self.sigma_b = bnd_cfg.get("sigma_b", 6.0)
        self.boundary_mode = bnd_cfg.get("mode", "gaussian_soft_field")

        # Teacher config.
        teacher_cfg = crisp_cfg.get("teacher", {})
        self.tau = teacher_cfg.get("tau", 1.0)
        self.gamma = teacher_cfg.get("gamma", 1.5)
        self.teacher_aggregation = str(teacher_cfg.get("aggregation", "weighted"))
        self.geometry_tau = float(crisp_cfg.get("geometry_target", {}).get("tau_g", 2.0))
        # Robustness studies; disabled by default.
        self.teacher_corruption = dict(teacher_cfg.get("corruption", {}) or {})
        self.annotation_noise = dict(crisp_cfg.get("annotation_noise", {}) or {})
        self.strict_teacher_requirement = teacher_cfg.get("strict", True)
        # Solver config.
        solver_cfg = crisp_cfg.get("solver", {})
        self.newton_steps = solver_cfg.get("newton_steps", 3)
        self.bisection_steps = solver_cfg.get("bisection_steps", 12)

        # Current CRISP schedule config. When absent, keep legacy warmup behavior for
        # focused unit tests and explicit debug configs.
        schedule_cfg = crisp_cfg.get("schedule", {})
        phases_cfg = train_cfg.get("phases", {})
        self.schedule_enabled = bool(schedule_cfg.get("enabled", bool(phases_cfg)))
        self.phase_i_epochs = int(
            phases_cfg.get("baseline_warmup", schedule_cfg.get("phase_i_epochs", 25))
        )
        self.phase_ii_epochs = int(
            phases_cfg.get("crisp_full", schedule_cfg.get("phase_ii_epochs", 65))
        )
        self.phase_iii_epochs = int(
            phases_cfg.get("finetune", schedule_cfg.get("phase_iii_epochs", 30))
        )
        self.phase_ii_ramp_epochs = int(
            phases_cfg.get("phase2_ramp_epochs", schedule_cfg.get("phase_ii_ramp_epochs", 10))
        )

        # Legacy warmup config.
        warmup_cfg = crisp_cfg.get("warmup", {})
        self.warmup_enabled = warmup_cfg.get("enabled", True)
        self.warmup_epochs = warmup_cfg.get("epochs", 15)

        # Mixed precision scaler.
        self.scaler = torch.amp.GradScaler(
            self.amp_device_type,
            enabled=self.mixed_precision and self.amp_device_type == "cuda",
        )

        if self.use_teachers and self.teacher_ensemble is None and self.strict_teacher_requirement:
            raise ValueError(
                "Configuration requests frozen teachers, but no teacher ensemble was built. "
                "Provide teacher checkpoints or disable teacher-based targets explicitly."
            )
        if self.use_amortization_loss and not self.use_projector:
            raise ValueError(
                "Amortization loss requires a learnable projector. Disable "
                "`use_amortization_loss` for projector-free ablations."
            )
        if self.target_mode not in {"hard_label", "boundary_posterior", "geometry_posterior", "boundary_hard"}:
            raise ValueError(f"Unknown target_mode '{self.target_mode}'.")

    @staticmethod
    def _stable_ids(batch: Dict[str, Any], batch_size: int) -> list[str]:
        meta = batch.get("meta", {})
        ids, datasets = meta.get("image_id"), meta.get("dataset_name")
        if not isinstance(ids, (list, tuple)) or len(ids) != batch_size:
            raise ValueError("Corruption studies require stable meta.image_id per image.")
        if not isinstance(datasets, (list, tuple)) or len(datasets) != batch_size:
            datasets = ["unknown"] * batch_size
        return [f"{d}/{i}" for d, i in zip(datasets, ids)]

    def _warmup_factor(self, epoch: int) -> float:
        """Linear warmup factor for λ, μ, β in early epochs (§15)."""
        if not self.warmup_enabled or epoch >= self.warmup_epochs:
            return 1.0
        return float(epoch + 1) / float(self.warmup_epochs)

    def _crisp_schedule_state(self, epoch: int) -> Dict[str, Any]:
        """
        Return the current CRISP schedule state for one epoch.

        Updated experimental contract:
        - Phase I: baseline-only warm-up for 25 epochs.
        - Phase II: CRISP active for 65 epochs with lambda/beta ramp over the
          first 10 epochs of this phase.
        - Phase III: full CRISP joint fine-tuning for 30 epochs.
        """
        if not self.schedule_enabled:
            factor = self._warmup_factor(epoch)
            return {
                "phase": "legacy",
                "phase_id": 0,
                "crisp_active": True,
                "lambda_factor": factor,
                "mu_factor": factor,
                "beta_factor": factor,
            }

        if epoch < self.phase_i_epochs:
            return {
                "phase": "phase_i_baseline",
                "phase_id": 1,
                "crisp_active": False,
                "lambda_factor": 0.0,
                "mu_factor": 1.0,
                "beta_factor": 0.0,
            }

        phase_ii_end = self.phase_i_epochs + self.phase_ii_epochs
        if epoch < phase_ii_end:
            phase_epoch = epoch - self.phase_i_epochs
            ramp_epochs = max(1, self.phase_ii_ramp_epochs)
            ramp = min(1.0, float(phase_epoch + 1) / float(ramp_epochs))
            return {
                "phase": "phase_ii_crisp",
                "phase_id": 2,
                "crisp_active": True,
                "lambda_factor": ramp,
                "mu_factor": 1.0,
                "beta_factor": ramp,
            }

        return {
            "phase": "phase_iii_finetune",
            "phase_id": 3,
            "crisp_active": True,
            "lambda_factor": 1.0,
            "mu_factor": 1.0,
            "beta_factor": 1.0,
        }

    def build_optimizer(self) -> torch.optim.Optimizer:
        """
        Build AdamW optimizer with separate lr for student and projector (§15).
        """
        if self.optimizer_name not in {"adamw", "adam"}:
            raise ValueError(
                f"Unsupported optimizer '{self.optimizer_name}'. "
                "Students use AdamW; Adam exists only for the UACANet teacher recipe (T01)."
            )
        train_cfg = self.config.get("training", {})
        lr_student = train_cfg.get("lr_student", 1e-4)
        lr_projector = train_cfg.get("lr_projector", 5e-4)
        wd = train_cfg.get("weight_decay", 1e-4)

        param_groups = [
            {"params": self.model.parameters(), "lr": lr_student},
        ]
        if self.projector is not None:
            param_groups.append(
                {"params": self.projector.parameters(), "lr": lr_projector}
            )

        if self.optimizer_name == "adam":
            return torch.optim.Adam(param_groups, weight_decay=wd)
        return torch.optim.AdamW(param_groups, weight_decay=wd)

    def build_scheduler(self, optimizer: torch.optim.Optimizer) -> Any:
        """
        Build the configured learning-rate scheduler (§15).
        """
        if self.scheduler_name == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.epochs, eta_min=1e-6
            )
        if self.scheduler_name == "poly":
            # UACANet recipe: lr * (1 - e/E)^gamma per epoch, floored at min_lr.
            gamma = float(self.scheduler_cfg.get("gamma", 0.9))
            floor = float(self.scheduler_cfg.get("min_lr", 1e-7))
            bases = [g["lr"] for g in optimizer.param_groups]
            return torch.optim.lr_scheduler.LambdaLR(
                optimizer,
                [lambda e, b=b: max(floor / b, (1.0 - e / self.epochs) ** gamma) for b in bases],
            )
        if self.scheduler_name == "step":
            # Polyp-PVT recipe: multiply by gamma every step_size epochs.
            return torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=int(self.scheduler_cfg.get("step_size", 50)),
                gamma=float(self.scheduler_cfg.get("gamma", 0.1)),
            )
        if self.scheduler_name in {"none", "off", "disabled"}:
            return None
        raise ValueError(
            f"Unsupported scheduler '{self.scheduler_name}'. "
            "Use `cosine` for the current protocol or `none` for explicit ablations."
        )

    def _train_bwcr_step(
        self, batch: Dict[str, Any], epoch: int
    ) -> TrainStepOutput:
        """Run the standalone source-only BWCR control at full fixed strength."""

        if self.bwcr_control is None:
            raise RuntimeError("BWCR step requested without a resolved control.")
        prepared = prepare_bwcr_training_batch(
            batch,
            contract=self.bwcr_control.augmentation,
            experiment_seed=self.seed,
            epoch=epoch,
            device=self.device,
        )

        with torch.amp.autocast(
            device_type=self.amp_device_type,
            enabled=self.mixed_precision and self.amp_device_type == "cuda",
        ):
            view1_output = self.model(prepared.view1_images)
            view2_output = self.model(prepared.view2_images)
            # Same rule as train_one_step: losses in float32, forward in AMP.
            view1_logits = view1_output.logits.float()
            view2_logits = view2_output.logits.float()

            final_losses = baseline_bce_dice_loss(
                view1_logits, prepared.view1_masks
            )
            final_loss = final_losses["loss"]
            native_aux = (
                pranet_native_side_losses(
                    {k: v.float() for k, v in view1_output.aux.items()}, prepared.view1_masks
                )
                if isinstance(self.model, PraNet)
                else None
            )
            supervised_host_loss = final_loss
            if native_aux is not None:
                supervised_host_loss = supervised_host_loss + native_aux[
                    "native_aux_loss"
                ]

            z1_inverse = torch.stack(
                [
                    inverse_align_bwcr_tensor(
                        view1_logits[index],
                        pair.view_0.record.geometry,
                        interpolation="bilinear",
                    )
                    for index, pair in enumerate(prepared.pairs)
                ]
            )
            z2_inverse = torch.stack(
                [
                    inverse_align_bwcr_tensor(
                        view2_logits[index],
                        pair.view_1.record.geometry,
                        interpolation="bilinear",
                    )
                    for index, pair in enumerate(prepared.pairs)
                ]
            )
            validity = torch.stack(
                [bwcr_validity_intersection(pair) for pair in prepared.pairs]
            )
            boundary_field = native_bwcr_boundary_field(prepared.canonical_masks)
            consistency = bwcr_consistency_loss(
                z1_inverse,
                z2_inverse,
                validity,
                boundary_field.lambda_map,
            )
            total = supervised_host_loss + consistency

        logs = {key: value.item() for key, value in final_losses.items()}
        logs["final_loss"] = final_loss.item()
        if native_aux is not None:
            logs.update({key: value.item() for key, value in native_aux.items()})
        logs.update(
            {
                "supervised_host_loss": supervised_host_loss.item(),
                "bwcr_consistency_loss": consistency.item(),
                "loss": total.item(),
            }
        )
        return TrainStepOutput(
            loss=total,
            logs=logs,
            tensors={
                "bwcr_view1_image": prepared.view1_images,
                "bwcr_view1_mask": prepared.view1_masks,
                "bwcr_view2_image": prepared.view2_images,
                "bwcr_z1_inverse": z1_inverse,
                "bwcr_z2_inverse": z2_inverse,
                "bwcr_validity": validity,
                "bwcr_lambda_map": boundary_field.lambda_map,
                "bwcr_consistency_loss": consistency,
                "supervised_host_loss": supervised_host_loss,
            },
        )

    def train_one_step(
        self, batch: Dict[str, Any], epoch: int, step: int
    ) -> TrainStepOutput:
        """
        Run one training step with the selected explicit method/control branch.
        """
        if self.bwcr_control is not None:
            return self._train_bwcr_step(batch, epoch)

        images = batch["image"].to(self.device)
        masks = batch["mask"].to(self.device)
        if self.annotation_noise.get("enabled"):
            # Joint annotation noise on the *training* mask, before any target,
            # boundary field or baseline loss is built (applies to every arm).
            masks = corrupt_annotation(
                masks, self._stable_ids(batch, masks.shape[0]), self.seed,
                max_radius=int(self.annotation_noise.get("max_radius", 3)),
                n_flip_boxes=int(self.annotation_noise.get("n_flip_boxes", 1)),
                flip_side=int(self.annotation_noise.get("flip_side", 24)),
            )

        with torch.amp.autocast(
            device_type=self.amp_device_type,
            enabled=self.mixed_precision and self.amp_device_type == "cuda",
        ):
            # --- Student forward ---
            if self.teacher_training_native_loss is not None:
                native = self.teacher_training_native_loss(self.model, images, masks)
                return TrainStepOutput(
                    loss=native["loss"],
                    logs={k: v.item() for k, v in native.items()},
                )
            out = self.model(images)
            # Forward passes may run in float16; every loss, target, solver and
            # diagnostic below is computed in float32 (see test_amp_safety).
            logits = out.logits.float()  # [B,1,H,W] — raw z, keeps gradients
            features = out.features      # decoder features for projector
            native_aux = (
                pranet_native_side_losses(
                    {k: v.float() for k, v in out.aux.items()}, masks
                )
                if isinstance(self.model, PraNet) else None
            )

            if not self.use_crisp:
                # Baseline: standard BCE + Dice.
                loss_dict = baseline_bce_dice_loss(logits, masks)
                final_loss = loss_dict["loss"]
                logs = {k: v.item() for k, v in loss_dict.items()}
                if self.margin_label_smoothing is not None:
                    margin_penalty = margin_label_smoothing_penalty(
                        logits, self.margin_label_smoothing.margin
                    )
                    weighted_margin = self.margin_label_smoothing.weight * margin_penalty
                    final_loss = final_loss + weighted_margin
                    logs.update({
                        "margin_penalty": margin_penalty.item(),
                        "weighted_margin_penalty": weighted_margin.item(),
                        "loss": final_loss.item(),
                    })
                return _training_output_with_native_aux(
                    final_loss,
                    logs,
                    native_aux,
                )

            # --- CRISP pipeline ---
            schedule = self._crisp_schedule_state(epoch)
            if not schedule["crisp_active"]:
                loss_dict = baseline_bce_dice_loss(logits, masks)
                logs = {k: v.item() for k, v in loss_dict.items()}
                logs.update({
                    "schedule/phase_id": float(schedule["phase_id"]),
                    "schedule/lambda_factor": float(schedule["lambda_factor"]),
                    "schedule/mu_factor": float(schedule["mu_factor"]),
                    "schedule/beta_factor": float(schedule["beta_factor"]),
                })
                return _training_output_with_native_aux(loss_dict["loss"], logs, native_aux)

            ids = self._stable_ids(batch, images.shape[0]) if self.teacher_corruption.get("enabled") else None
            # 1. Boundary weighting field.
            wb = compute_boundary_weight(masks, sigma_b=self.sigma_b, mode=self.boundary_mode)
            wb = wb.to(self.device)

            # 2. Target construction.
            lam = self.lambda_value * float(schedule["lambda_factor"])
            if self.target_mode == "boundary_posterior":
                if self.use_teachers and self.teacher_ensemble is not None:
                    teacher_probs = self.teacher_ensemble(images)
                    if self.teacher_corruption.get("enabled"):
                        teacher_probs = corrupt_teachers(
                            teacher_probs, ids, self.seed,
                            kind=str(self.teacher_corruption["kind"]),
                            correlated=bool(self.teacher_corruption.get("correlated", False)),
                            radius=int(self.teacher_corruption.get("radius", 5)),
                            n_boxes=int(self.teacher_corruption.get("n_boxes", 2)),
                            side=int(self.teacher_corruption.get("side", 48)),
                        )
                    pT, _ = aggregate_teacher_posterior(
                        teacher_probs,
                        tau=self.tau,
                        gamma=self.gamma,
                        mode=self.teacher_aggregation,
                    )
                elif self.allow_self_ensemble_teacher:
                    pT = torch.sigmoid(logits.detach())
                else:
                    raise ValueError(
                        "boundary_posterior target requested without a frozen teacher ensemble. "
                        "Set `allow_self_ensemble_teacher=true` only for explicit teacher-free ablations."
                    )
                t_star = compute_boundary_posterior_target(
                    masks,
                    wb,
                    pT.detach(),
                    lambda_value=lam,
                )
            elif self.target_mode == "geometry_posterior":
                # Teacher-free matched control: annotation-geometry posterior.
                pT = geometry_posterior(masks, tau_g=self.geometry_tau)
                t_star = compute_boundary_posterior_target(masks, wb, pT, lambda_value=lam)
            elif self.target_mode == "boundary_hard":
                # p_T := y. t* = y exactly, but the boundary weighting of the
                # task loss and the projection are kept.
                pT = masks.float()
                t_star = compute_boundary_posterior_target(masks, wb, pT, lambda_value=lam)
            else:
                t_star = masks.float()
            t_eps = clip_posterior_target(t_star, eps_target=self.eps_target)

            # 4. Projector forward or identity alpha.
            if self.use_projector and self.projector is not None:
                alpha_hat = self.projector(features, logits).float()
            else:
                alpha_hat = torch.ones_like(logits)

            # 5. Calibrated probability.
            # With projector_grad_source="amort" (E05) BCE and Dice see
            # sg[alpha_hat]: the data fit reaches the projector only through
            # explicit regression. The identity prior mu (1-w_b)(alpha_hat-1)^2
            # keeps its gradient in every variant; without it the projector would
            # receive no signal at all where w_b = 0 and E05-E04 would mix the
            # source of supervision with an unanchored interior.
            amort_only = self.use_projector and self.projector_grad_source == "amort"
            alpha_for_task = alpha_hat.detach() if amort_only else alpha_hat
            p_tilde = calibrate_logits_with_alpha(logits, alpha_for_task)

            # 6. Task loss.
            mu_w = self.mu_value * float(schedule["mu_factor"])
            task_dict = crisp_task_loss(
                p_tilde,
                t_eps,
                wb,
                alpha_hat,
                masks,
                lambda_value=lam,
                mu_value=mu_w,
                eta_dice=self.eta_dice,
                apply_boundary_weight=self.use_boundary_weighted_task,
                apply_identity_regularization=self.use_identity_regularization,
                scaled_logits=alpha_for_task * logits,
            )

            solver_diag: Dict[str, torch.Tensor] = {}
            mask_diag: Dict[str, torch.Tensor] = (
                masking_diagnostics(logits, wb, zeta=self.zeta, zmax=self.zmax)
                if self.use_projector else {}
            )
            if not self.use_amortization_loss and self.use_projector and self.log_amortization_gap:
                # Task-only arms (E04): alpha* is computed for the gap
                # diagnostic only; it never enters the loss.
                with torch.no_grad():
                    alpha_star_diag, _ = solve_alpha_star(
                        logits, t_eps, wb, lambda_value=lam, mu_value=mu_w,
                        alpha_min=self.alpha_min, alpha_max=self.alpha_max,
                        zmax=self.zmax, zeta=self.zeta,
                        newton_steps=self.newton_steps, bisection_steps=self.bisection_steps,
                    )
                    solver_diag = dict(amortization_gap_diagnostics(
                        alpha_hat, alpha_star_diag, wb, logits, zeta=self.zeta, zmax=self.zmax,
                    ))
            if self.use_amortization_loss:
                # 7. Detached local solver for alpha*.
                alpha_star, solver_diag = solve_alpha_star(
                    logits,
                    t_eps,
                    wb,
                    lambda_value=lam,
                    mu_value=mu_w,
                    alpha_min=self.alpha_min,
                    alpha_max=self.alpha_max,
                    zmax=self.zmax,
                    zeta=self.zeta,
                    newton_steps=self.newton_steps,
                    bisection_steps=self.bisection_steps,
                )

                # 8. Amortization loss.
                beta_w = self.beta_value * float(schedule["beta_factor"])
                amort_dict = crisp_amortization_loss(
                    alpha_hat,
                    alpha_star,
                    wb,
                    logits,
                    zeta=self.zeta,
                    zmax=self.zmax,
                )

                if self.log_amortization_gap:
                    with torch.no_grad():
                        solver_diag = {**solver_diag, **amortization_gap_diagnostics(
                            alpha_hat, alpha_star, wb, logits, zeta=self.zeta, zmax=self.zmax,
                        )}

                # 9. Total CRISP loss.
                total_dict = crisp_total_loss(task_dict, amort_dict, beta_value=beta_w)
            else:
                total_dict = {"loss": task_dict["task_loss"], **task_dict}

        logs = {k: v.item() for k, v in total_dict.items() if v.ndim == 0}
        logs.update({f"solver/{k}": v.item() for k, v in solver_diag.items()})
        if self.use_crisp:
            logs.update({k: v.item() for k, v in locals().get("mask_diag", {}).items()})
        logs.update({
            "schedule/phase_id": float(schedule["phase_id"]),
            "schedule/lambda_factor": float(schedule["lambda_factor"]),
            "schedule/mu_factor": float(schedule["mu_factor"]),
            "schedule/beta_factor": float(schedule["beta_factor"]),
        })

        return _training_output_with_native_aux(total_dict["loss"], logs, native_aux)

    def train_one_epoch(self, dataloader: Any, epoch: int) -> Dict[str, float]:
        """Train for one epoch and aggregate logging statistics."""
        self.model.train()
        if self.projector is not None:
            self.projector.train()

        optimizer = self._optimizer
        all_logs: list[Dict[str, float]] = []
        accum = self.grad_accum_steps
        # An incomplete last group is dropped, like drop_last at the effective batch.
        usable = (len(dataloader) // accum) * accum if accum > 1 else None

        optimizer.zero_grad()
        micro = 0
        for step, batch in enumerate(dataloader):
            if usable is not None and step >= usable:
                break
            output = self.train_one_step(batch, epoch, step)
            if not torch.isfinite(output.loss.detach()):
                # A non-finite loss is a bug, not an overflow: GradScaler would
                # silently skip the step and the run would look healthy.
                self._nonfinite_steps += 1
                logger.error("Non-finite loss at epoch %d step %d: %s",
                             epoch + 1, step, output.logs)
                if self._nonfinite_steps >= self.max_nonfinite_steps:
                    raise FloatingPointError(
                        f"{self._nonfinite_steps} non-finite training losses; aborting run."
                    )
                optimizer.zero_grad()
                micro = 0
                continue

            self.scaler.scale(output.loss / accum).backward()
            all_logs.append(output.logs)
            micro += 1
            if micro < accum:
                continue
            micro = 0

            if self.gradient_clip_norm > 0:
                self.scaler.unscale_(optimizer)
                params = list(self.model.parameters())
                if self.projector is not None:
                    params += list(self.projector.parameters())
                if self.gradient_clip_mode == "value":
                    nn.utils.clip_grad_value_(params, self.gradient_clip_norm)
                else:
                    norm = nn.utils.clip_grad_norm_(params, self.gradient_clip_norm)
                    if torch.isfinite(norm):   # inf only on a scaler overflow step
                        all_logs[-1] = {**all_logs[-1], "grad_norm": float(norm)}
            self.scaler.step(optimizer)
            self.scaler.update()
            optimizer.zero_grad()

        if self._scheduler is not None:
            self._scheduler.step()

        # Aggregate logs.
        from crisp.metrics.aggregation import average_metric_dicts
        avg = average_metric_dicts(all_logs)
        return avg

    def _checkpoint_state(
        self,
        epoch: int,
        train_metrics: Dict[str, float],
        val_metrics: Optional[Dict[str, float]] = None,
        best_val_metric: Optional[float] = None,
        best_boundary_f1: Optional[float] = None,
        best_bece: Optional[float] = None,
        best_epoch: Optional[int] = None,
        selection_metric: str = SELECTION_METRIC,
        full: bool = False,
    ) -> Dict[str, Any]:
        """
        Build a reproducibility-focused checkpoint payload.

        best.pt / final.pt hold weights, config, metrics and provenance. The
        optimizer, scheduler and scaler states (three times the size) are added
        only for the rolling last.pt (``full=True``), the file runs resume from.
        """
        if self.run_record is None:
            self.run_record = run_provenance(self.config)
        selection = {
            "metric": selection_metric,
            "best_val_metric": best_val_metric,
            "best_boundary_f1": best_boundary_f1,
            "best_bece": best_bece,
            "best_epoch": best_epoch,
        }
        return {
            "epoch": epoch,
            "seed": self.seed,
            "model_state_dict": self.model.state_dict(),
            "projector_state_dict": (
                self.projector.state_dict() if self.projector is not None else None
            ),
            **({
                "optimizer_state_dict": self._optimizer.state_dict(),
                "scheduler_state_dict": (
                    self._scheduler.state_dict() if self._scheduler is not None else None
                ),
                "grad_scaler_state_dict": self.scaler.state_dict(),
            } if full else {}),
            "config": self.config,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "best_val_metric": best_val_metric,
            "best_boundary_f1": best_boundary_f1,
            "best_bece": best_bece,
            "best_epoch": best_epoch,
            "selection_metric": selection_metric,
            "provenance": checkpoint_provenance(self.run_record, epoch, selection),
        }

    @staticmethod
    def _append_jsonl(output_dir: Any, record: Dict[str, Any]) -> None:
        """Append one machine-readable log line (epoch metrics) to train_log.jsonl."""
        clean = {k: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
                 for k, v in record.items()}
        with open(Path(output_dir) / "train_log.jsonl", "a") as handle:
            handle.write(json.dumps(clean) + "\n")

    @staticmethod
    def _validation_candidate(epoch: int, val_metrics: Dict[str, float]) -> _ValidationCandidate:
        """Read and validate the three source-validation selection metrics."""
        def metric(name: str, aliases: tuple[str, ...]) -> float:
            for key in aliases:
                if key in val_metrics:
                    value = float(val_metrics[key])
                    if not math.isfinite(value):
                        raise ValueError(f"Epoch {epoch} validation {name} is non-finite: {value}")
                    return value
            raise ValueError(f"Epoch {epoch} validation {name} is missing")

        return _ValidationCandidate(
            epoch=epoch,
            boundary_f1=metric("boundary_f1", ("boundary_f1", "B-F1", "bf1")),
            bece=metric("bece", ("bece", "bECE")),
            dice=metric("dice", ("dice", "mDice")),
        )

    @staticmethod
    def _select_validation_candidate(candidates: Sequence[_ValidationCandidate]) -> _ValidationCandidate:
        """Select from the global B-F1 window, then bECE, Dice, and epoch."""
        if not candidates:
            raise ValueError("Checkpoint selection requires validation candidates")
        b_max = max(candidate.boundary_f1 for candidate in candidates)
        eligible = (
            candidate for candidate in candidates
            if candidate.boundary_f1 >= b_max - BOUNDARY_F1_WINDOW
        )
        return min(eligible, key=lambda candidate: (candidate.bece, -candidate.dice, candidate.epoch))

    def _prune_selection_candidates(
        self, candidates: Sequence[_ValidationCandidate], candidate_paths: dict[int, Path],
        selected_epoch: int,
    ) -> None:
        """Delete candidate checkpoints that can no longer be selected.

        A candidate leaves the B-F1 window for good once the running best B-F1
        exceeds its value by more than the window, so its file is dead weight
        (PraNet: ~130 MB per file, up to 95 eligible epochs per run).
        """
        if self.keep_selection_candidates or not candidates:
            return
        b_max = max(candidate.boundary_f1 for candidate in candidates)
        for candidate in candidates:
            path = candidate_paths.get(candidate.epoch)
            if path is None or candidate.epoch == selected_epoch:
                continue
            if candidate.boundary_f1 < b_max - BOUNDARY_F1_WINDOW and path.exists():
                path.unlink()
                candidate_paths.pop(candidate.epoch, None)

    def _seed_epoch(self, epoch: int) -> None:
        """Reseed every RNG from (seed, epoch).

        Data order, augmentation and dropout of an epoch then depend only on the
        seed and the epoch: a resumed run replays exactly the epochs an
        uninterrupted one would have run, and all arms of a host see the same
        batches for the same seed, which is what the seed-paired statistics assume.
        """
        digest = hashlib.sha256(f"{self.seed}:{epoch}".encode()).digest()
        value = int.from_bytes(digest[:8], "big") % (2 ** 63)
        torch.manual_seed(value)
        np.random.seed(value % (2 ** 32))
        random.seed(value)

    def _restore(self, state: Dict[str, Any], output_dir: Path) -> list[_ValidationCandidate]:
        """Restore a rolling checkpoint and discard anything newer than it."""
        self.model.load_state_dict(state["model_state_dict"])
        if self.projector is not None:
            self.projector.load_state_dict(state["projector_state_dict"])
        self._optimizer.load_state_dict(state["optimizer_state_dict"])
        if self._scheduler is not None:
            self._scheduler.load_state_dict(state["scheduler_state_dict"])
        self.scaler.load_state_dict(state["grad_scaler_state_dict"])
        self._nonfinite_steps = int(state["fit_state"]["nonfinite_steps"])
        done = int(state["epoch"])
        for path in output_dir.glob("selection_epoch_*.pt"):
            if int(path.stem.rsplit("_", 1)[1]) > done + 1:
                path.unlink()
        log = output_dir / "train_log.jsonl"
        if log.exists():
            kept = [line for line in log.read_text().splitlines()
                    if line.strip() and int(json.loads(line)["epoch"]) <= done + 1]
            log.write_text("".join(line + "\n" for line in kept))
        return [_ValidationCandidate(**c) for c in state["fit_state"]["candidates"]]

    def fit(
        self, train_loader: Any, val_loader: Optional[Any] = None,
        resume_state: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Run the full training loop across all epochs.

        Parameters
        ----------
        train_loader:
            Training dataloader.
        val_loader:
            Optional validation dataloader used for checkpoint selection.
        resume_state:
            Content of a rolling ``last.pt``; training continues at the next epoch.

        Files written to ``output_dir``: ``best.pt`` (selected weights),
        ``final.pt`` (weights after the last epoch), ``last.pt`` (rolling full
        state, removed on completion), ``selection.json``, ``train_log.jsonl``
        and, last of all, ``run_complete.json``.
        """
        self._optimizer = self.build_optimizer()
        self._scheduler = self.build_scheduler(self._optimizer)

        output_dir = Path(self.config.get("output_dir", "outputs"))
        output_dir.mkdir(parents=True, exist_ok=True)
        best: Optional[_ValidationCandidate] = None
        selection_metric = SELECTION_METRIC
        candidates: list[_ValidationCandidate] = []
        candidate_paths: dict[int, Path] = {}
        start_epoch = 0
        if self.require_validation and val_loader is None:
            raise ValueError(
                "This experiment requires a source-validation loader for current-protocol "
                "checkpoint selection, but no validation loader was provided."
            )
        if resume_state is None and val_loader is not None and (output_dir / "best.pt").exists():
            raise FileExistsError(f"Selection checkpoint already exists: {output_dir / 'best.pt'}")
        if self.run_record is None:
            self.run_record = run_provenance(
                self.config, train_dataset=getattr(train_loader, "dataset", None)
            )
        if resume_state is not None:
            candidates = self._restore(resume_state, output_dir)
            start_epoch = int(resume_state["epoch"]) + 1
            candidate_paths = {c.epoch: path for c in candidates
                               if (path := output_dir / f"selection_epoch_{c.epoch + 1}.pt").exists()}
            best = self._select_validation_candidate(candidates) if candidates else None
            logger.info("Resuming after epoch %d (last.pt).", start_epoch)

        def best_fields(candidate: Optional[_ValidationCandidate]) -> Dict[str, Any]:
            if candidate is None:
                return {"best_val_metric": -float("inf")}
            return {"best_val_metric": candidate.boundary_f1, "best_boundary_f1": candidate.boundary_f1,
                    "best_bece": candidate.bece, "best_epoch": candidate.epoch}

        train_batches = len(train_loader) if hasattr(train_loader, "__len__") else "unknown"
        val_batches = len(val_loader) if (val_loader is not None and hasattr(val_loader, "__len__")) else 0
        logger.info(
            "Starting training: device=%s method=%s epochs=%d train_batches=%s val_batches=%s output_dir=%s",
            self.device,
            self.method_name,
            self.epochs,
            train_batches,
            val_batches,
            output_dir,
        )

        for epoch in range(start_epoch, self.epochs):
            schedule = self._crisp_schedule_state(epoch) if self.use_crisp else {
                "phase": "baseline",
                "phase_id": 0,
                "crisp_active": False,
                "lambda_factor": 0.0,
                "mu_factor": 0.0,
                "beta_factor": 0.0,
            }
            logger.info(
                "Starting epoch %d/%d phase=%s lambda_factor=%.4f beta_factor=%.4f",
                epoch + 1,
                self.epochs,
                schedule["phase"],
                float(schedule["lambda_factor"]),
                float(schedule["beta_factor"]),
            )
            self._seed_epoch(epoch)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            epoch_start = time.perf_counter()
            avg_logs = self.train_one_epoch(train_loader, epoch)
            memory: Dict[str, float] = {}
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                memory = {"gpu_peak_gb": torch.cuda.max_memory_reserved() / 2 ** 30}
            epoch_seconds = time.perf_counter() - epoch_start
            logger.info("Epoch %d/%d — %s", epoch + 1, self.epochs, avg_logs)
            log_metrics(avg_logs, epoch, "train")
            self._append_jsonl(output_dir, {"epoch": epoch + 1, "split": "train",
                                            "phase": schedule["phase"],
                                            "epoch_seconds": epoch_seconds,
                                            "lr": self._optimizer.param_groups[0]["lr"],
                                            "amp_scale": self.scaler.get_scale(),
                                            **memory, **avg_logs})

            # Validation (if loader provided).
            if val_loader is not None:
                from crisp.engine.evaluator import Evaluator
                evaluator = Evaluator(self.model, self.projector, self.config)
                val_metrics = evaluator.evaluate_dataset(
                    val_loader, "val", projector_on=self.use_projector,
                )
                log_metrics(val_metrics, epoch, "val")
                self._append_jsonl(output_dir, {"epoch": epoch + 1, "split": "val", **val_metrics})

                candidate = self._validation_candidate(epoch, val_metrics)
                if epoch + 1 >= self.selection_min_epoch:
                    candidates.append(candidate)
                    b_max = max(item.boundary_f1 for item in candidates)
                    if candidate.boundary_f1 >= b_max - BOUNDARY_F1_WINDOW:
                        candidate_path = output_dir / f"selection_epoch_{epoch + 1}.pt"
                        if candidate_path.exists():
                            raise FileExistsError(f"Selection candidate already exists: {candidate_path}")
                        save_checkpoint(
                            candidate_path,
                            self._checkpoint_state(
                                epoch=epoch, train_metrics=avg_logs, val_metrics=val_metrics,
                                selection_metric=selection_metric, **best_fields(candidate),
                            ),
                        )
                        candidate_paths[epoch] = candidate_path

                    selected = self._select_validation_candidate(candidates)
                    if best is None or selected.epoch != best.epoch:
                        best = selected
                        partial = output_dir / "best.pt.partial"
                        shutil.copyfile(candidate_paths[selected.epoch], partial)
                        os.replace(partial, output_dir / "best.pt")
                        (output_dir / "selection.json").write_text(json.dumps({
                            "selected_epoch": selected.epoch + 1, "rule": selection_metric,
                            "val_boundary_f1": selected.boundary_f1, "val_bece": selected.bece,
                            "val_dice": selected.dice,
                            "selection_min_epoch": self.selection_min_epoch}, indent=2))

            if self.last_checkpoint_every > 0 and (epoch + 1) % self.last_checkpoint_every == 0:
                save_checkpoint(output_dir / "last.pt", {
                    **self._checkpoint_state(epoch=epoch, train_metrics=avg_logs, full=True,
                                             selection_metric=selection_metric, **best_fields(best)),
                    "fit_state": {"candidates": [asdict(c) for c in candidates],
                                  "nonfinite_steps": self._nonfinite_steps},
                })
            # Only after last.pt is on disk: a replayed epoch must find its files.
            if best is not None:
                self._prune_selection_candidates(candidates, candidate_paths, best.epoch)

            every = self.periodic_checkpoint_every
            if every > 0 and (epoch + 1) % every == 0:
                save_checkpoint(output_dir / f"epoch_{epoch + 1}.pt", self._checkpoint_state(
                    epoch=epoch, train_metrics=avg_logs, selection_metric=selection_metric,
                    **best_fields(best)))
            if epoch == self.epochs - 1:
                save_checkpoint(output_dir / "final.pt", self._checkpoint_state(
                    epoch=epoch, train_metrics=avg_logs, selection_metric=selection_metric,
                    **best_fields(best)))

        # best.pt is a copy of the selected candidate; the remaining in-window
        # candidates are no longer needed.
        if not self.keep_selection_candidates and (output_dir / "best.pt").is_file():
            for path in output_dir.glob("selection_epoch_*.pt"):
                path.unlink()

        # Completion marker: the Slurm wrapper treats a run as finished only if
        # this file exists (best.pt alone is written from the first eligible epoch).
        (output_dir / "run_complete.json").write_text(json.dumps({
            "epochs": self.epochs,
            "selected_epoch": None if best is None else best.epoch + 1,
            "selection_min_epoch": self.selection_min_epoch,
            "nonfinite_steps": self._nonfinite_steps,
        }, indent=2))
        (output_dir / "last.pt").unlink(missing_ok=True)
