#!/usr/bin/env python3
"""Choose every swept hyperparameter on source validation (manuscript Section 6.6).

    python tools/v2/select_hyperparameters.py --checkpoints-root $CRISP_OUTPUT_ROOT/checkpoints
    python tools/v2/select_hyperparameters.py --checkpoints-root ... --metrics-root ... --apply

For every sweep the seed-mean source-validation metrics of the selected
checkpoints are compared with the checkpoint rule: within 0.002 of the best B-F1,
lowest bECE, then highest mDice, then the locked value. Test metrics are never read.

``--apply`` writes experiments/selected_hyperparameters.yaml and regenerates the
configs. If a value changed, the pilot runs were trained with the old one: their
E06/E07 directories are renamed to v2_LOCKED_pranet_<ID> (they remain the
locked rows of the sensitivity table) and the other CRISP pilot arms are moved
to superseded/. Tier 1 then trains the main tables with the selected values.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
WINDOW = 0.002


def value_suffix(value) -> str:
    return "_".join(str(v).replace(".", "p") for v in (value if isinstance(value, list) else [value]))


def seed_means(run_root: Path, seeds) -> dict[str, float]:
    records = []
    for seed in seeds:
        run = run_root / f"seed_{seed}"
        if not (run / "run_complete.json").is_file():
            raise FileNotFoundError(f"unfinished or missing run: {run}")
        records.append(json.loads((run / "selection.json").read_text()))
    return {k: statistics.mean(r[f"val_{k}"] for r in records) for k in ("boundary_f1", "bece", "dice")}


def choose(rows: list[dict], locked: str) -> dict:
    best = max(r["boundary_f1"] for r in rows)
    eligible = [r for r in rows if r["boundary_f1"] >= best - WINDOW]
    return min(eligible, key=lambda r: (r["bece"], -r["dice"], r["suffix"] != locked))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoints-root", type=Path, required=True)
    ap.add_argument("--metrics-root", type=Path)
    ap.add_argument("--matrix", type=Path, default=ROOT / "experiments/matrix.yaml")
    ap.add_argument("--selected", type=Path, default=ROOT / "experiments/selected_hyperparameters.yaml")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    matrix = yaml.safe_load(args.matrix.read_text())
    seeds = matrix["seeds_pilot"]
    overrides, changed, table = {}, [], []
    for exp in matrix["experiments"]:
        if not exp.get("sweep"):
            continue
        (keys, values), = exp["sweep"].items()
        locked, reference = exp["centre"]["value"], exp["centre"]["same_as"]
        rows = []
        for value in values:
            suffix = value_suffix(value)
            name = (f"v2_{reference}_pranet" if suffix == locked
                    else f"v2_{exp['id'].replace('-', '')}_pranet_{suffix}")
            rows.append({"value": value, "suffix": suffix, **seed_means(args.checkpoints_root / name, seeds)})
        winner = choose(rows, locked)
        for row in rows:
            mark = ("<- selected" if row is winner else "") + (" (locked)" if row["suffix"] == locked else "")
            print(f"{exp['id']:9s} {str(row['value']):13s} B-F1 {row['boundary_f1']:.4f}  "
                  f"bECE {row['bece']:.4f}  mDice {row['dice']:.4f}  {mark}")
        table.append({"sweep": exp["id"], "selected": winner["value"], "locked": locked})
        if winner["suffix"] != locked:
            changed.append(exp["id"])
            vals = winner["value"] if isinstance(winner["value"], list) else [winner["value"]]
            overrides.update(zip(keys.split(","), vals))
    print("changed:", ", ".join(changed) or "none (locked configuration confirmed)")
    if not args.apply:
        return 0
    if overrides:
        if args.metrics_root is None:
            ap.error("--apply with changed values needs --metrics-root")
        members = next(e for e in matrix["experiments"] if e["id"] == "P-GATE")["members"]
        for root in (args.checkpoints_root, args.metrics_root):
            for arm in members:
                source = root / f"v2_{arm}_pranet"
                if arm == "E00" or not source.is_dir():
                    continue
                target = (root / f"v2_LOCKED_pranet_{arm}" if arm in ("E06", "E07")
                          else root.parent / "superseded" / root.name / source.name)
                if target.exists():
                    raise FileExistsError(target)
                target.parent.mkdir(parents=True, exist_ok=True)
                source.rename(target)
                print(f"moved {source} -> {target}")
    args.selected.write_text(
        "# Written by tools/v2/select_hyperparameters.py --apply (source validation only).\n"
        + yaml.safe_dump({"overrides": overrides, "record": table}, sort_keys=False))
    subprocess.run([sys.executable, str(ROOT / "tools/v2/make_configs.py")], check=True)
    print(f"wrote {args.selected}; commit it together with configs/experiment/v2/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
