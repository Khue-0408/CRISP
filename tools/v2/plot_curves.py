#!/usr/bin/env python3
"""Training curves of every run as PNG: loss, source-validation B-F1, bECE, gradient norm.

    python tools/v2/plot_curves.py --output-root $CRISP_OUTPUT_ROOT   # -> $CRISP_OUTPUT_ROOT/curves/

One figure per config, one line per seed. The shaded epochs are not eligible for
checkpoint selection; the dot marks the selected epoch. Diagnostics only.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from monitor import read_log  # type: ignore  # noqa: E402

PANELS = (("train", "loss", "training loss"), ("val", "boundary_f1", "source-val B-F1"),
          ("val", "bece", "source-val bECE"), ("train", "grad_norm", "gradient norm (before clipping)"))


def plot(config_dir: Path, out: Path) -> bool:
    runs = [r for r in sorted(config_dir.glob("seed_*")) if (r / "train_log.jsonl").exists()]
    if not runs:
        return False
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.6), constrained_layout=True)
    for run in runs:
        train, val = read_log(run / "train_log.jsonl")
        rows = {"train": train, "val": val}
        selection = run / "selection.json"
        best = json.loads(selection.read_text()) if selection.exists() else None
        for ax, (split, key, title) in zip(axes, PANELS):
            points = [(r["epoch"], r[key]) for r in rows[split] if key in r]
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("epoch")
            if not points:
                continue
            line, = ax.plot(*zip(*points), lw=1.1, label=run.name.replace("seed_", ""))
            if best and split == "val":
                value = dict(points).get(best["selected_epoch"])
                if value is not None:
                    ax.plot(best["selected_epoch"], value, "o", ms=5, color=line.get_color())
        if best and best.get("selection_min_epoch", 1) > 1 and run is runs[0]:
            for ax in axes:
                ax.axvspan(0, best["selection_min_epoch"] - 0.5, color="0.92", zorder=0)
    axes[0].legend(fontsize=8, title="seed")
    fig.suptitle(config_dir.name, fontsize=11)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{config_dir.name}.png", dpi=130)
    plt.close(fig)
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-root", type=Path, default=os.environ.get("CRISP_OUTPUT_ROOT"))
    args = ap.parse_args()
    if args.output_root is None:
        ap.error("set CRISP_OUTPUT_ROOT or pass --output-root")
    root = Path(args.output_root)
    n = sum(plot(d, root / "curves") for d in sorted((root / "checkpoints").iterdir()) if d.is_dir())
    print(f"wrote {n} figures to {root / 'curves'}")


if __name__ == "__main__":
    main()
