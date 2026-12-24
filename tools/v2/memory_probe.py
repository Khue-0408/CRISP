#!/usr/bin/env python3
"""Peak GPU memory and speed of real training steps, before spending GPU hours.

    python tools/v2/memory_probe.py --out probe.json            # default set below
    python tools/v2/memory_probe.py --configs v2_T01_uacanet    # one config

Each config is run as it will be trained (host, projector, teachers, batch size,
accumulation, AMP) for a few optimizer steps on random images. Teachers have
random weights: memory and time do not depend on them, so this works before T01
and T02 exist. ``hours`` is a rough lower bound (steps only: no data loading, no
validation). Exits 1 if a config does not fit.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ("v2_T01_uacanet", "v2_T02_polyp_pvt", "v2_E06_pranet", "v2_E06_unet",
           "v2_E06_unetpp", "v2_E12_unet", "v2_C02_pranet", "v2_C02_unet")
N_TRAIN = 1305


def random_batch(batch: int, size: int) -> dict:
    masks = torch.zeros(batch, 1, size, size)
    masks[:, :, size // 4: size // 2, size // 4: size // 2] = 1.0
    ids = [f"probe{i}" for i in range(batch)]
    # canonical_* is read by the BWCR control only (352x352, not normalized).
    full = torch.zeros(batch, 1, 352, 352)
    full[:, :, 100:200, 100:200] = 1.0
    return {"image": torch.randn(batch, 3, size, size), "mask": masks,
            "canonical_image": torch.rand(batch, 3, 352, 352), "canonical_mask": full,
            "meta": {"image_id": ids, "dataset_name": ["Kvasir-SEG"] * batch, "split": ["train"] * batch,
                     "source_representation": ["canonical_pre_stochastic"] * batch}}


def build_trainer(config: dict):
    from crisp.engine.trainer import Trainer
    from crisp.models.teacher_wrapper import FrozenTeacher, TeacherEnsemble
    from crisp.registry import build_model, build_projector, get_model_decoder_channels

    model = build_model(config)
    method = config.get("method", {})
    projector = (build_projector(config, in_channels=get_model_decoder_channels(model))
                 if method.get("use_projector") else None)
    teachers = None
    if method.get("use_teachers"):
        teachers = TeacherEnsemble([
            FrozenTeacher(build_model({"model": t["model_config"]}), checkpoint_path="",
                          teacher_name=t["name"], allow_uninitialized_for_testing=True)
            for t in config["teacher_pool"]["teachers"] if t.get("enabled")])
    return Trainer(model, projector, teachers, config)


def probe(name: str, steps: int, size: int) -> dict:
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        cfg = compose(config_name=f"experiment/v2/{name}", overrides=["seed=0"])
    config = {k: OmegaConf.to_container(cfg[k], resolve=True) for k in
              ("model", "method", "crisp", "training", "teacher_training", "calibration_control",
               "bwcr", "protocol_profile") if k in cfg and OmegaConf.is_config(cfg[k])}
    for key in ("teacher_pool", "source_data"):      # hold paths that need not exist here
        if key in cfg:
            config[key] = OmegaConf.to_container(cfg[key], resolve=False)
    for key in ("experiment_name", "protocol_profile", "seed"):
        if key in cfg and not OmegaConf.is_missing(cfg, key):
            config[key] = cfg[key]
    training = config["training"]
    batch, accum = int(training["batch_size"]), int(training.get("grad_accum_steps", 1))
    epochs = int(training["total_epochs"])
    trainer = build_trainer(config)
    trainer._optimizer = trainer.build_optimizer()
    trainer._scheduler = None
    late = epochs - 1                               # every CRISP term at full weight
    data = [random_batch(batch, size) for _ in range(accum)]
    trainer.train_one_epoch(data, late)             # warm-up: allocator, cuDNN
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trainer.train_one_epoch(data * steps, late)
    if cuda:
        torch.cuda.synchronize()
    seconds = (time.perf_counter() - start) / (steps * accum)
    per_epoch = seconds * math.floor(N_TRAIN / batch)
    return {"config": name, "batch": batch, "accum": accum, "seconds_per_batch": round(seconds, 3),
            "hours": round(per_epoch * epochs / 3600, 1),
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2) if cuda else None}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="*", default=list(DEFAULT))
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--image-size", type=int, default=352)
    ap.add_argument("--allow-cpu", action="store_true", help="code-path test only")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if not torch.cuda.is_available() and not args.allow_cpu:
        sys.exit("CUDA required (or --allow-cpu to test the code path).")
    total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30 if torch.cuda.is_available() else None
    rows, failed = [], 0
    for name in args.configs:
        try:
            row = probe(name, args.steps, args.image_size)
        except torch.cuda.OutOfMemoryError:
            row, failed = {"config": name, "error": "out of memory"}, failed + 1
        rows.append(row)
        print(row, flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    report = {"device": torch.cuda.get_device_name(0) if total else "cpu",
              "total_gb": round(total, 2) if total else None, "rows": rows}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))
    if failed:
        print(f"{failed} config(s) do not fit on {report['device']} ({report['total_gb']} GB)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
