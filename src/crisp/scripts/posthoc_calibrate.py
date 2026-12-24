"""
Post-hoc calibration entry point (source-only protocol).

CRISP invariants preserved
-------------------------
This script must not change CRISP’s training objective or inference definition.
It operates strictly as a *post-hoc* calibrator:
- fits calibrator parameters on **source validation** only (no target leakage),
- evaluates on frozen logits/probabilities from a trained checkpoint,
- does not invoke CRISP’s detached local solver at inference,
- does not change geometry training code paths.

Implemented post-hoc baselines
------------------------------
- global temperature scaling (TS),
- boundary temperature scaling (bTS) on top-k w_b pixels,
- selective temperature scaling (STS),
- histogram binning (BBQ-style lightweight baseline),
- the CRISP projector head trained post hoc on the frozen baseline (C04).

Local Temperature Scaling is protocol-blocked because the retained implementation
requires target-label-derived boundary weights during application and the current
manuscript does not specify a target-blind replacement.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import hydra
import torch
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from crisp.engine.checkpointing import load_checkpoint
from crisp.metrics.calibration import (
    boundary_area_weighted_ece,
    boundary_brier_score,
    boundary_expected_calibration_error,
    boundary_negative_log_likelihood,
    brier_score,
    expected_calibration_error,
    negative_log_likelihood,
    off_boundary_expected_calibration_error,
    thresholded_adaptive_calibration_error,
)
from crisp.modules.boundary import compute_boundary_weight
from crisp.modules.posthoc import (
    BoundaryTemperatureScaler,
    HistogramBinningCalibrator,
    LOCAL_TS_PROTOCOL_BLOCK_MESSAGE,
    PostHocFitArtifacts,
    SelectiveTemperatureScaler,
    TemperatureScaler,
)
from crisp.modules.posthoc_projector import (
    PosthocProjectorConfig,
    apply_posthoc_projector,
    fit_posthoc_projector,
)
from crisp.data.clinicdb_sequences import sequence_group
from crisp.registry import build_dataset, build_model
from crisp.utils.logging import setup_logger
from crisp.utils.seed import seed_everything
from crisp.utils.serialization import save_json


def _block_target_dependent_local_ts(methods: List[Any]) -> None:
    """Reject Local TS before any scientific output path or artifact is created."""
    if any(str(method).lower() in {"lts", "local_ts"} for method in methods):
        raise RuntimeError(LOCAL_TS_PROTOCOL_BLOCK_MESSAGE)


@torch.no_grad()
def _collect_val_tensors(
    model: torch.nn.Module,
    dataloader: Any,
    device: torch.device,
    sigma_b: float,
    boundary_mode: str,
    features_out: List[torch.Tensor] | None = None,
    groups_out: List[str] | None = None,
    head: torch.nn.Module | None = None,
    head_probs_out: List[torch.Tensor] | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Collect frozen logits, labels, and boundary weights from a source validation loader.

    ``features_out`` / ``groups_out`` additionally collect the tap features and the
    cross-validation group of every image (source validation, C04 only); with
    ``head`` the C04 probabilities are computed on the fly into
    ``head_probs_out`` so that target features never have to be stored.
    """
    model.eval()
    all_logits: List[torch.Tensor] = []
    all_labels: List[torch.Tensor] = []
    all_wb: List[torch.Tensor] = []
    for batch in dataloader:
        x = batch["image"].to(device)
        y = batch["mask"].to(device)
        out = model(x)
        z = out.logits.detach()
        if features_out is not None:
            features_out.append(out.features.detach().float().cpu())
        if groups_out is not None:
            meta = batch["meta"]
            groups_out.extend(sequence_group(d, i) for d, i in zip(meta["dataset_name"], meta["image_id"]))
        if head is not None:
            head_probs_out.append(apply_posthoc_projector(head, out.features, z).cpu())
        wb = compute_boundary_weight(y, sigma_b=sigma_b, mode=boundary_mode).detach()
        all_logits.append(z)
        all_labels.append(y.detach())
        all_wb.append(wb)
    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0), torch.cat(all_wb, dim=0)


def _resolve_eval_dataset_config(config: dict, dataset_name: str) -> dict:
    eval_data = config.get("eval_data", {})
    if isinstance(eval_data, dict) and dataset_name in eval_data:
        return {**config, "source_data": eval_data[dataset_name]}
    raise KeyError(
        f"Missing eval_data entry for dataset '{dataset_name}'. "
        "Add it to the experiment config to avoid target-eval/source-data leakage."
    )


def _compute_metrics_from_probs(
    probs: torch.Tensor,
    labels: torch.Tensor,
    wb: torch.Tensor,
    ece_bins: int,
    top_percent: float,
    tace_threshold: float,
) -> Dict[str, float]:
    # Aggregate globally (flatten).
    ece = expected_calibration_error(probs, labels, n_bins=ece_bins).item()
    bece = boundary_expected_calibration_error(
        probs, labels, wb, n_bins=ece_bins, top_percent=top_percent
    ).item()
    ba_ece = boundary_area_weighted_ece(
        probs, labels, wb, n_bins=ece_bins, top_percent=top_percent
    ).item()
    off_bece = off_boundary_expected_calibration_error(
        probs, labels, wb, n_bins=ece_bins, top_percent=top_percent
    ).item()
    tace = thresholded_adaptive_calibration_error(
        probs, labels, threshold=tace_threshold
    ).item()
    brier = brier_score(probs, labels).item()
    nll = negative_log_likelihood(probs, labels).item()
    boundary_brier = boundary_brier_score(probs, labels, wb).item()
    boundary_nll = boundary_negative_log_likelihood(probs, labels, wb).item()
    return {
        "boundary_brier": boundary_brier,
        "boundary_nll": boundary_nll,
        "ece": ece,
        "bece": bece,
        "ba_ece": ba_ece,
        "off_bece": off_bece,
        "tace": tace,
        "brier": brier,
        "nll": nll,
    }


@hydra.main(version_base=None)
def main(cfg: DictConfig) -> None:
    config = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    assert isinstance(config, dict)

    configured_methods = config.get("posthoc_methods", ["ts"])
    methods = (
        [configured_methods]
        if isinstance(configured_methods, str)
        else list(configured_methods)
    )
    _block_target_dependent_local_ts(methods)

    seed_everything(config.get("seed", 0))
    output_dir = Path(to_absolute_path(config.get("posthoc_output_dir", "outputs/posthoc")))
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logger(output_dir)

    checkpoint_path = config.get("checkpoint", None)
    if checkpoint_path is None:
        raise ValueError("Missing required `checkpoint` override for post-hoc calibration.")

    # Build model (projector intentionally unused here: post-hoc is applied to frozen logits).
    model = build_model(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    ckpt = load_checkpoint(Path(to_absolute_path(str(checkpoint_path))))
    trained_as = (ckpt.get("provenance") or {}).get("experiment")
    if trained_as is not None and trained_as != config.get("experiment_name"):
        raise ValueError(f"Checkpoint was trained as {trained_as!r}, config is {config.get('experiment_name')!r}.")
    model.load_state_dict(ckpt["model_state_dict"])

    # Build SOURCE validation loader only (source-only protocol).
    val_cfg = config.get("posthoc_val_data", None)
    if val_cfg is None:
        # Fallback: use source_data with split="val".
        val_cfg = config.get("source_data", {})
    val_ds_config = {**config, "source_data": val_cfg}
    val_dataset = build_dataset(val_ds_config, split="val")
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(config.get("posthoc_batch_size", 8)),
        shuffle=False,
        num_workers=int(val_cfg.get("num_workers", 4)),
        pin_memory=bool(val_cfg.get("pin_memory", True)),
    )

    crisp_cfg = config.get("crisp", {})
    bnd_cfg = crisp_cfg.get("boundary", {})
    sigma_b = float(bnd_cfg.get("sigma_b", 6.0))
    boundary_mode = str(bnd_cfg.get("mode", "gaussian_soft_field"))

    eval_cfg = config.get("eval", {})
    ece_bins = int(eval_cfg.get("ece", {}).get("bins", 15)) if isinstance(eval_cfg, dict) else 15
    top_percent = float(eval_cfg.get("boundary_support", {}).get("top_percent", 20.0)) if isinstance(eval_cfg, dict) else 20.0
    tace_threshold = float(eval_cfg.get("tace", {}).get("threshold", 1.0e-3)) if isinstance(eval_cfg, dict) else 1.0e-3

    needs_projector = any(str(m).lower() == "posthoc_projector" for m in methods)
    val_features: List[torch.Tensor] | None = [] if needs_projector else None
    val_groups: List[str] | None = [] if needs_projector else None
    logits, labels, wb = _collect_val_tensors(
        model, val_loader, device, sigma_b=sigma_b, boundary_mode=boundary_mode,
        features_out=val_features, groups_out=val_groups,
    )

    # Fit calibrator(s) on source-val only.
    results: Dict[str, Any] = {"checkpoint": str(checkpoint_path), "methods": {}}
    fitted_calibrators: Dict[str, Any] = {}

    for m in methods:
        m = str(m).lower()
        artifacts: PostHocFitArtifacts | None = None
        if m == "ts":
            cal = TemperatureScaler()
            cal.fit(logits, labels)
            artifacts = PostHocFitArtifacts(method="ts", params={"temperature": float(cal.temperature)})
            probs = cal.transform(logits)
        elif m == "bts":
            cal = BoundaryTemperatureScaler()
            artifacts = cal.fit(logits, labels, wb, top_percent=top_percent)
            probs = cal.transform(logits)
        elif m == "sts":
            thr = float(config.get("posthoc_selective_threshold", 0.5))
            cal = SelectiveTemperatureScaler(threshold=thr)
            cal.fit(logits, labels)
            artifacts = PostHocFitArtifacts(method="sts", params={"temperature": float(cal.temperature), "threshold": thr})
            probs = cal.transform(logits)
        elif m == "lts":
            raise RuntimeError(LOCAL_TS_PROTOCOL_BLOCK_MESSAGE)
        elif m == "posthoc_projector":
            fit_cfg = PosthocProjectorConfig(
                **{"seed": int(config.get("seed", 0)), **(config.get("posthoc_projector", {}) or {})})
            features = torch.cat(val_features, dim=0)
            cal, record = fit_posthoc_projector(features, logits.cpu(), labels.cpu(), val_groups, fit_cfg, device)
            torch.save({"state_dict": cal.state_dict(), "fit": record}, output_dir / "posthoc_projector.pt")
            bs = fit_cfg.batch_size
            probs = torch.cat([
                apply_posthoc_projector(cal, features[i:i + bs].to(device), logits[i:i + bs].to(device)).to(logits.device)
                for i in range(0, logits.shape[0], bs)], dim=0)
            artifacts = PostHocFitArtifacts(method="posthoc_projector", params=record)
        elif m == "histbin":
            cal = HistogramBinningCalibrator(n_bins=ece_bins)
            artifacts = cal.fit(torch.sigmoid(logits), labels)
            probs = cal.transform(torch.sigmoid(logits))
        else:
            raise ValueError(f"Unknown posthoc method '{m}'.")

        fitted_calibrators[m] = cal
        metrics = _compute_metrics_from_probs(probs, labels, wb, ece_bins, top_percent, tace_threshold)
        results["methods"][m] = {"fit": artifacts.params if artifacts else {}, "val_metrics": metrics}

        # Save per-method artifact.
        save_json(output_dir / f"posthoc_{m}_source_val.json", {"fit": artifacts.params if artifacts else {}, "val_metrics": metrics})

    # Optional: evaluate these post-hoc calibrators on target datasets using frozen checkpoint logits.
    if bool(config.get("posthoc_eval_targets", False)):
        datasets = config.get("eval_datasets")
        if not isinstance(datasets, (list, tuple)) or not datasets:
            raise ValueError(
                "Target post-hoc evaluation requires an explicit nonempty eval_datasets list."
            )
        # Same dataset resolution as crisp.scripts.evaluate (explicit eval_data
        # entries or auto-discovered local test folders). A missing target dataset
        # fails loudly: silently skipping it would let a table be generated from
        # an incomplete evaluation.
        from crisp.data.evaluation_membership import validate_evaluation_membership
        from crisp.protocol import (
            validate_current_evaluation_membership_mode,
            validate_current_evaluation_protocol,
        )
        from crisp.scripts.evaluate import _resolve_eval_dataset_entries, apply_evaluation_membership
        validate_current_evaluation_protocol(config)
        for ds_name, ds_config in _resolve_eval_dataset_entries(config):
            ds_config = apply_evaluation_membership(config, ds_name, ds_config)
            dataset = build_dataset(ds_config, split="test")
            membership = getattr(dataset, "evaluation_membership_provenance", None)
            if not isinstance(membership, dict) or membership["sample_count"] != len(dataset):
                raise ValueError(f"Post-hoc dataset {ds_name} has no valid membership provenance.")
            validate_evaluation_membership(membership)
            validate_current_evaluation_membership_mode(config, ds_name, membership)
            save_json(output_dir / f"{ds_name}.membership.json", membership)
            tgt_data_cfg = ds_config.get("source_data", {})
            loader = DataLoader(
                dataset,
                batch_size=int(config.get("posthoc_batch_size", 8)),
                shuffle=False,
                num_workers=int(tgt_data_cfg.get("num_workers", 4)),
                pin_memory=bool(tgt_data_cfg.get("pin_memory", True)),
            )

            # Collect logits/labels/wb on target for consistent metric computation (no fitting).
            head_probs: List[torch.Tensor] = []
            tgt_logits, tgt_labels, tgt_wb = _collect_val_tensors(
                model, loader, device, sigma_b=sigma_b, boundary_mode=boundary_mode,
                head=fitted_calibrators.get("posthoc_projector"), head_probs_out=head_probs,
            )

            for m in methods:
                m = str(m).lower()
                calibrator = fitted_calibrators[m]
                if m in {"ts", "bts", "sts"}:
                    probs = calibrator.transform(tgt_logits)
                elif m == "lts":
                    raise RuntimeError(LOCAL_TS_PROTOCOL_BLOCK_MESSAGE)
                elif m == "histbin":
                    probs = calibrator.transform(torch.sigmoid(tgt_logits))
                elif m == "posthoc_projector":
                    probs = torch.cat(head_probs, dim=0).to(tgt_logits.device)
                else:
                    raise ValueError(f"No target transform for post-hoc method '{m}'.")

                metrics = _compute_metrics_from_probs(
                    probs, tgt_labels, tgt_wb, ece_bins, top_percent, tace_threshold
                )
                save_json(output_dir / f"{ds_name}_posthoc_{m}.json", metrics)

    save_json(output_dir / "posthoc_summary.json", results)


if __name__ == "__main__":
    main()
