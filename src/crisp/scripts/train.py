"""
CLI entry point for training experiments.

CRISP invariants preserved
-------------------------
This file is *wiring only*. It must not modify CRISP's mathematical objects:
- the forward path remains on raw student logits ``z`` (Trainer controls this),
- the local solver branch remains detached and produces explicit ``alpha_star``,
- the projector output is bounded per-pixel in ``[alpha_min, alpha_max]``.

The main responsibility here is to compose Hydra configs coherently with the
`configs/` folder so the repository is runnable via:

  python -m crisp.scripts.train --config-path ../../../configs --config-name experiment/taskA_pranet_crisp
"""

from __future__ import annotations

from torch.utils.data import DataLoader

import hydra
from omegaconf import DictConfig, OmegaConf

from crisp.models.teacher_wrapper import FrozenTeacher, TeacherEnsemble
from crisp.modules.bwcr_control import resolve_bwcr_control
from crisp.modules.margin_label_smoothing import resolve_margin_label_smoothing_control
from crisp.protocol import validate_current_training_protocol
from crisp.registry import (
    build_dataset,
    build_model,
    build_projector,
    get_model_decoder_channels,
)
from crisp.engine.trainer import Trainer
from crisp.utils.logging import setup_logger
from crisp.utils.model_loading import load_model_checkpoint
from crisp.utils.paths import ensure_dir, ensure_local_workspace, resolve_path
from crisp.utils.provenance import run_provenance, write_provenance
from crisp.utils.seed import seed_everything
from crisp.utils.serialization import save_yaml


def _strict_teacher_loading(cfg: dict) -> bool:
    """Return whether the current config requires a fully specified teacher pool."""
    return bool(cfg.get("crisp", {}).get("teacher", {}).get("strict", True))


def _teacher_model_config(entry: dict) -> dict | None:
    """Normalize verbose and shorthand teacher-pool config entries."""
    model_cfg = entry.get("model_config", None)
    if isinstance(model_cfg, dict):
        return dict(model_cfg)

    model_value = entry.get("model", None)
    if isinstance(model_value, dict):
        return dict(model_value)
    if not isinstance(model_value, str):
        return None

    name = model_value.lower()
    aliases = {
        "uacanet_l": {
            "name": "uacanet_l",
            "in_channels": 3,
            "num_classes": 1,
            "channels": 256,
            "output_stride": 16,
            "pretrained": False,
        },
        "uacanet": {
            "name": "uacanet",
            "in_channels": 3,
            "num_classes": 1,
            "channels": 256,
            "output_stride": 16,
            "pretrained": False,
        },
        "polyp_pvt": {
            "name": "polyp_pvt",
            "in_channels": 3,
            "num_classes": 1,
            "channel": 32,
        },
    }
    return dict(aliases.get(name, {"name": model_value}))


def _maybe_initialize_student(model: object, cfg: dict) -> None:
    """
    Optionally initialize the student model from an external checkpoint.

    This is a [RECOMMENDED] reproducibility hook for:
    - baseline U-Net training from an existing initialization checkpoint,
    - CRISP fine-tuning from a trained U-Net baseline.
    """
    init_cfg = cfg.get("student_init", {})
    checkpoint = init_cfg.get("checkpoint", None)
    if checkpoint is None or not str(checkpoint).strip():
        return

    load_model_checkpoint(
        model,
        resolve_path(str(checkpoint)),
        strict=bool(init_cfg.get("strict", True)),
        state_dict_keys=init_cfg.get("state_dict_keys"),
        prefixes_to_strip=init_cfg.get("prefixes_to_strip"),
        auto_download=bool(init_cfg.get("download", {}).get("enabled", False)),
        download_url=init_cfg.get("download", {}).get("url"),
        description=f"student initialization checkpoint for {type(model).__name__}",
    )


def _initialize_backbone(model: object, cfg: dict) -> None:
    """Load ImageNet (or other) weights into one named submodule, strictly.

    Config::

        backbone_init:
          checkpoint: ${oc.env:CRISP_ASSET_ROOT}/backbones/res2net50_v1b_26w_4s-3cf99910.pth
          module: model.resnet        # dotted attribute path inside the adapter
          strict: true
          required: true              # current protocol: missing file is an error

    The observed SHA-256 is written back into ``cfg['backbone_init']`` so that
    it lands in resolved_config.yaml and run.provenance.json.
    """
    init_cfg = cfg.get("backbone_init") or {}
    checkpoint = init_cfg.get("checkpoint")
    if not checkpoint or not str(checkpoint).strip():
        if init_cfg.get("required", False):
            raise ValueError("backbone_init.required is true but no checkpoint is configured.")
        return
    import torch
    from crisp.utils.provenance import file_sha256

    path = resolve_path(str(checkpoint))
    if not path.is_file():
        raise FileNotFoundError(
            f"Backbone initialization checkpoint not found: {path}. "
            "Run `python tools/assets/fetch_assets.py --group backbones` first."
        )
    target = model
    for attr in str(init_cfg.get("module", "")).split("."):
        if attr:
            target = getattr(target, attr)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    result = target.load_state_dict(state, strict=bool(init_cfg.get("strict", True)))
    if getattr(result, "missing_keys", None):
        raise ValueError(f"Backbone checkpoint {path} leaves keys uninitialized: {result.missing_keys[:5]}")
    observed = file_sha256(path)
    expected = init_cfg.get("sha256")
    if expected and str(expected) != observed:
        raise ValueError(f"Backbone checkpoint digest mismatch for {path}: {observed} != {expected}")
    cfg["backbone_init"] = {**init_cfg, "sha256_observed": observed,
                            "missing_keys": list(getattr(result, "missing_keys", []) or []),
                            "unexpected_keys": list(getattr(result, "unexpected_keys", []) or [])}


def _load_resume_state(output_dir, config: dict, fresh_record: dict) -> tuple[dict, dict]:
    """Return (rolling checkpoint, original run record) of an interrupted run.

    A resumed run must be the same run: identical resolved configuration, code
    revision, split manifests and teacher bytes. ``CRISP_ALLOW_CODE_CHANGE=1``
    waives only the code revision (e.g. after fixing a monitoring script); the
    change is recorded in resume_log.jsonl.
    """
    import datetime
    import json
    import os

    from crisp.engine.checkpointing import load_checkpoint

    record = json.loads((output_dir / "run.provenance.json").read_text())
    for key in ("config_sha256", "external_artifact_identity"):
        if record[key] != fresh_record[key]:
            raise ValueError(f"Cannot resume {output_dir}: {key} differs from the interrupted run.")
    old, new = record["git"].get("sha"), fresh_record["git"].get("sha")
    if old != new and os.environ.get("CRISP_ALLOW_CODE_CHANGE") != "1":
        raise ValueError(
            f"Cannot resume {output_dir}: code revision changed ({old} -> {new}). "
            "Restart the run, or set CRISP_ALLOW_CODE_CHANGE=1 if training code is unaffected."
        )
    state = load_checkpoint(output_dir / "last.pt")
    if state["provenance"]["run_id"] != record["run_id"]:
        raise ValueError(f"Cannot resume {output_dir}: last.pt belongs to another run.")
    with open(output_dir / "resume_log.jsonl", "a") as handle:
        handle.write(json.dumps({
            "after_epoch": int(state["epoch"]) + 1, "git_sha": new,
            "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "device": fresh_record["environment"]["device"],
            "time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        }) + "\n")
    return state, record


def _maybe_build_teacher_ensemble(cfg: dict) -> TeacherEnsemble | None:
    """
    Build an optional teacher ensemble from config.

    Expected (minimal) config shape
    -------------------------------
    teachers:
      - name: uacanet_l
        model: uacanet_l
        checkpoint: /path/to/checkpoint.pt

    Returns ``None`` if no valid teachers are specified.

    Notes
    -----
    Teachers are used only during CRISP training to form ``p_T`` and remain frozen.
    """
    teachers_cfg = cfg.get("teachers", None)
    if not teachers_cfg:
        teachers_cfg = cfg.get("teacher_pool", {}).get("teachers", None)
    if not teachers_cfg:
        teachers_cfg = cfg.get("crisp", {}).get("teacher", {}).get("teachers", None)
    if not teachers_cfg:
        return None

    strict = _strict_teacher_loading(cfg)
    teachers: list[FrozenTeacher] = []
    errors: list[str] = []
    enabled_teacher_count = 0
    for t in teachers_cfg:
        if not isinstance(t, dict):
            errors.append("Teacher config entry must be a mapping.")
            continue
        if not bool(t.get("enabled", True)):
            continue
        enabled_teacher_count += 1
        model_cfg = _teacher_model_config(t)
        ckpt = t.get("checkpoint", None)
        download_cfg = t.get("download", {})
        if not model_cfg:
            errors.append("Teacher config entry is missing the `model` block.")
            continue
        if ckpt is None or not str(ckpt).strip():
            errors.append(
                f"Teacher '{t.get('name', model_cfg.get('name', 'unknown'))}' "
                "requires a nonempty pretrained checkpoint artifact path."
            )
            continue

        ckpt_path = resolve_path(str(ckpt))
        try:
            teacher_model = build_model({"model": model_cfg})
            teachers.append(
                FrozenTeacher(
                    teacher_model,
                    checkpoint_path=ckpt_path,
                    checkpoint_loading=t.get("checkpoint_loading"),
                    auto_download=bool(download_cfg.get("enabled", False)),
                    download_url=download_cfg.get("url"),
                    teacher_name=t.get("name", model_cfg.get("name", "unknown")),
                )
            )
        except Exception as exc:
            errors.append(
                f"Failed to build/load teacher '{t.get('name', model_cfg.get('name', 'unknown'))}' "
                f"from checkpoint '{ckpt_path}': {exc}"
            )

    if strict and errors:
        joined = "\n- ".join(errors)
        raise ValueError(
            "The current CRISP protocol requires a complete frozen teacher pool.\n"
            f"- {joined}"
        )
    if not teachers:
        return None
    if strict and len(teachers) != enabled_teacher_count:
        raise ValueError(
            "Teacher ensemble is incomplete under strict CRISP mode. "
            f"Built {len(teachers)} teachers from {enabled_teacher_count} enabled entries."
        )
    return TeacherEnsemble(teachers)


@hydra.main(version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Main training entry point invoked from the command line.

    Supports both baseline and CRISP methods from the same entry point
    using configuration switches.
    """
    config = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    assert isinstance(config, dict), "Hydra config must resolve to a dict-like structure."
    validate_current_training_protocol(config)
    margin_control = resolve_margin_label_smoothing_control(config)
    bwcr_control = resolve_bwcr_control(config)

    # Setup.
    seed = config.get("seed", 0)
    seed_everything(seed)
    workspace_cfg = config.get("workspace", {})
    if bool(workspace_cfg.get("auto_create", False)):
        ensure_local_workspace(workspace_cfg.get("root", "."))
    # Hydra changes the working directory; always anchor outputs to the original cwd.
    output_dir = ensure_dir(resolve_path(config.get("output_dir", "outputs")))
    setup_logger(output_dir)
    # Write-once: a finished run is never touched. An interrupted run continues
    # from its rolling last.pt only when asked to (++resume=auto).
    resume = str(config.pop("resume", "never")).lower()
    resuming = False
    if (output_dir / "resolved_config.yaml").exists() or (output_dir / "run.provenance.json").exists():
        resuming = (resume == "auto" and (output_dir / "last.pt").is_file()
                    and not (output_dir / "run_complete.json").exists())
        if not resuming:
            raise FileExistsError(f"Training run artifacts already exist in {output_dir}.")

    # Build model.
    model = build_model(config)
    _initialize_backbone(model, config)
    _maybe_initialize_student(model, config)

    # Build projector (if CRISP).
    projector = None
    method_cfg = config.get("method", {})
    if method_cfg.get("use_projector", False):
        decoder_ch = get_model_decoder_channels(model)
        projector = build_projector(config, in_channels=decoder_ch)

    # Build teacher ensemble (if CRISP + teachers).
    # Teacher-free arms (E00-E02, E07, E08, T0x) must neither load nor record
    # teachers: loading them would make those arms depend on teacher files and
    # put teacher digests into their provenance.
    uses_teachers = bool(method_cfg.get("use_teachers", False))
    teacher_ensemble = (
        None if (margin_control is not None or not uses_teachers)
        else _maybe_build_teacher_ensemble(config)
    )
    if bwcr_control is not None:
        teacher_ensemble = None

    # Build datasets and dataloaders.
    train_cfg = config.get("training", {})
    require_validation = bool(train_cfg.get("require_validation", False))
    batch_size = train_cfg.get("batch_size", 16)
    data_cfg = config.get("source_data", {})
    num_workers = int(data_cfg.get("num_workers", train_cfg.get("num_workers", 4)))
    pin_memory = bool(data_cfg.get("pin_memory", True))

    train_dataset = build_dataset(config, split="train")
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )

    # Validation loader. Current-protocol experiment configs require source validation
    # for model selection; debug configs may disable it explicitly.
    val_loader = None
    if require_validation:
        try:
            val_dataset = build_dataset(config, split="val")
        except (FileNotFoundError, KeyError) as exc:
            raise ValueError(
                "This experiment requires source validation for current-protocol model "
                "selection, but the validation split could not be built."
            ) from exc
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
    else:
        try:
            val_dataset = build_dataset(config, split="val")
            val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_memory,
            )
        except (FileNotFoundError, KeyError):
            val_loader = None

    # Capture the actual validated split and loaded teacher artifacts before training.
    run_record = run_provenance(config, train_dataset=train_dataset)
    resume_state = None
    if resuming:
        resume_state, run_record = _load_resume_state(output_dir, config, run_record)
    else:
        write_provenance(output_dir / "run.provenance.json", run_record)
        save_yaml(output_dir / "resolved_config.yaml", config)

    # Build trainer and run.
    trainer = Trainer(
        model=model,
        projector=projector,
        teacher_ensemble=teacher_ensemble,
        config=config,
        run_record=run_record,
    )
    trainer.fit(train_loader, val_loader, resume_state=resume_state)


if __name__ == "__main__":
    main()
