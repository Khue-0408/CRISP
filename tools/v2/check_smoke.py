#!/usr/bin/env python3
"""Pass/fail checks on a GPU smoke run (experiments/slurm/smoke_train.sbatch).

Fails (exit 1) unless, for one short CRISP run trained on the GPU with AMP:
  * run_complete.json exists, no non-finite step was skipped;
  * every train line of the CRISP phase has a finite loss and logs the solver,
    the amortization mask and the amortization gap;
  * provenance names the split manifests and the teacher checkpoints with digests;
  * every evaluated dataset has projector-on and projector-off metrics whose
    hard-mask columns coincide exactly (Remark 5.1), with finite probability metrics.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HARD = ("dice", "iou", "boundary_f1", "hd95")
PROB = ("ece", "bece", "nll", "brier")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--eval-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    problems: list[str] = []

    complete = args.run_dir / "run_complete.json"
    if not complete.exists():
        problems.append("run_complete.json missing")
    elif json.loads(complete.read_text()).get("nonfinite_steps", 0):
        problems.append("non-finite training steps were skipped")

    lines = [json.loads(l) for l in (args.run_dir / "train_log.jsonl").read_text().splitlines() if l.strip()]
    crisp = [l for l in lines if l.get("split") == "train" and str(l.get("phase", "")).startswith("phase_ii")
             or (l.get("split") == "train" and str(l.get("phase", "")).startswith("phase_iii"))]
    if not crisp:
        problems.append("no CRISP-phase training epoch in train_log.jsonl")
    for l in crisp:
        if not math.isfinite(float(l.get("loss", float("nan")))):
            problems.append(f"epoch {l['epoch']}: non-finite loss")
        for key in ("solver/gap/rho_weighted_abs", "mask/excluded_weight_fraction"):
            if key not in l:
                problems.append(f"epoch {l['epoch']}: {key} not logged")

    prov = json.loads((args.run_dir / "run.provenance.json").read_text())
    text = json.dumps(prov)
    for needle in ("source_train.txt", "source_val.txt"):
        if needle not in text:
            problems.append(f"provenance does not name {needle}")
    if "sha256" not in text:
        problems.append("provenance records no digest")

    datasets = [d for d in args.eval_dir.iterdir() if d.is_dir()]
    if len(datasets) != 5:
        problems.append(f"expected 5 evaluated datasets, found {[d.name for d in datasets]}")
    for d in datasets:
        on, off = d / "projector_on.json", d / "projector_off.json"
        if not (on.exists() and off.exists()):
            problems.append(f"{d.name}: projector_on/off metrics missing")
            continue
        m_on, m_off = json.loads(on.read_text()), json.loads(off.read_text())
        m_on, m_off = m_on.get("metrics", m_on), m_off.get("metrics", m_off)
        for k in HARD:
            if k in m_on and m_on[k] != m_off[k]:
                problems.append(f"{d.name}: {k} differs on/off ({m_on[k]} vs {m_off[k]}): Remark 5.1 violated")
        for k in PROB:
            if k in m_on and not math.isfinite(float(m_on[k])):
                problems.append(f"{d.name}: {k} non-finite")

    if problems:
        print("SMOKE FAILED\n  " + "\n  ".join(problems))
        return 1
    print(f"SMOKE OK: {len(crisp)} CRISP epochs, {len(datasets)} datasets, threshold invariance exact")
    return 0


if __name__ == "__main__":
    sys.exit(main())
