#!/usr/bin/env python3
"""State of one training directory, for the Slurm wrapper.

    python tools/v2/run_state.py --run-dir DIR --config v2_E06_pranet --seed 2026

Prints one word:
  new        nothing there: start from scratch
  complete   run_complete.json exists: skip
  resume     interrupted, last.pt present: continue
  restart    interrupted before the first rolling checkpoint: move aside, start over
  stale      the directory belongs to another configuration (exit code 4), e.g. after
             select_hyperparameters.py changed a value: never skip or resume silently
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SECTIONS = ("model", "method", "crisp", "training", "calibration_control", "teacher_training")


def state_of(run_dir: Path, config: str, seed: int) -> str:
    record = run_dir / "resolved_config.yaml"
    if not run_dir.is_dir() or not any(run_dir.iterdir()):
        return "new"
    if not record.is_file():
        return "restart"
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        wanted = compose(config_name=f"experiment/v2/{config}", overrides=[f"seed={seed}"])
    found = yaml.safe_load(record.read_text())
    for section in SECTIONS:
        want = OmegaConf.to_container(wanted[section], resolve=True) if section in wanted else None
        if want != found.get(section):
            return "stale"
    if int(found.get("seed", -1)) != seed:
        return "stale"
    if (run_dir / "run_complete.json").is_file() and (run_dir / "best.pt").is_file():
        return "complete"
    return "resume" if (run_dir / "last.pt").is_file() else "restart"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    state = state_of(args.run_dir, args.config, args.seed)
    print(state)
    return 4 if state == "stale" else 0


if __name__ == "__main__":
    sys.exit(main())
