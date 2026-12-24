#!/usr/bin/env python3
"""One-screen status of every training run (standard library only, no GPU).

    python tools/v2/monitor.py                    # $CRISP_OUTPUT_ROOT, once
    python tools/v2/monitor.py --watch 60         # refresh every minute
    python tools/v2/monitor.py --active           # hide finished runs

States: done, running, STALLED (no new epoch for 4 epochs' time and >20 min; normal
while a job waits in the queue), partial (no epoch finished yet).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import time
from pathlib import Path


def read_log(path: Path) -> tuple[list[dict], list[dict]]:
    train, val = [], []
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue                                  # line being written right now
        (train if row.get("split") == "train" else val).append(row)
    return train, val


def describe(run: Path, now: float) -> dict:
    row = {"run": f"{run.parent.name}/{run.name}", "state": "partial", "epoch": "-", "eta": "-",
           "sec": "-", "loss": "-", "bf1": "-", "bece": "-", "best": "-", "gb": "-", "note": ""}
    log = run / "train_log.jsonl"
    if not log.exists():
        return row
    train, val = read_log(log)
    if not train:
        return row
    total = None
    config = run / "resolved_config.yaml"
    if config.exists():
        for line in config.read_text().splitlines():
            if line.strip().startswith("total_epochs:"):
                total = int(float(line.split(":", 1)[1]))
                break
    last = train[-1]
    epoch = int(last["epoch"])
    seconds = statistics.median(r["epoch_seconds"] for r in train[-5:])
    row.update(epoch=f"{epoch}/{total or '?'}", sec=f"{seconds:.0f}", loss=f"{last.get('loss', float('nan')):.4f}",
               gb=f"{last['gpu_peak_gb']:.1f}" if "gpu_peak_gb" in last else "-")
    if val:
        row.update(bf1=f"{val[-1]['boundary_f1']:.4f}", bece=f"{val[-1]['bece']:.4f}")
    if (run / "selection.json").exists():
        row["best"] = str(json.loads((run / "selection.json").read_text())["selected_epoch"])
    notes = []
    if (run / "run_complete.json").exists():
        done = json.loads((run / "run_complete.json").read_text())
        row["state"] = "done"
        if done.get("nonfinite_steps"):
            notes.append(f"{done['nonfinite_steps']} non-finite steps")
    else:
        age = now - log.stat().st_mtime
        row["state"] = "STALLED" if age > max(1200.0, 4 * seconds) else "running"
        if total:
            wall = (val[-1:] and len(train) > 1) and seconds * 1.15 or seconds
            left = (total - epoch) * wall
            row["eta"] = f"{left / 3600:.1f}h"
        if row["state"] == "STALLED":
            notes.append(f"last epoch {age / 60:.0f} min ago")
    if (run / "resume_log.jsonl").exists():
        notes.append(f"resumed x{len((run / 'resume_log.jsonl').read_text().splitlines())}")
    row["note"] = "; ".join(notes)
    return row


COLUMNS = (("run", 34), ("state", 8), ("epoch", 8), ("eta", 7), ("sec", 5), ("loss", 8),
           ("bf1", 7), ("bece", 7), ("best", 5), ("gb", 5), ("note", 0))


def render(root: Path, active: bool) -> str:
    now = time.time()
    runs = sorted(p for p in (root / "checkpoints").glob("*/seed_*") if p.is_dir())
    rows = [describe(r, now) for r in runs]
    counts = {s: sum(r["state"] == s for r in rows) for s in ("done", "running", "STALLED", "partial")}
    lines = [time.strftime("%Y-%m-%d %H:%M:%S") + "   " + "  ".join(f"{k}: {v}" for k, v in counts.items()),
             " ".join(name.ljust(width) for name, width in COLUMNS)]
    for row in rows:
        if active and row["state"] == "done":
            continue
        lines.append(" ".join(str(row[name])[:width or None].ljust(width) for name, width in COLUMNS))
    usage = os.statvfs(root)
    lines.append(f"free space on output filesystem: {usage.f_bavail * usage.f_frsize / 2 ** 30:.0f} GB")
    try:
        queue = subprocess.run(["squeue", "--me", "-o", "%.12i %.30j %.8T %.10M %.10l %R"],
                               capture_output=True, text=True, timeout=20)
        if queue.returncode == 0:
            lines += ["", queue.stdout.rstrip()]
    except (OSError, subprocess.TimeoutExpired):
        pass
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-root", type=Path, default=os.environ.get("CRISP_OUTPUT_ROOT"))
    ap.add_argument("--watch", type=int, default=0, metavar="SECONDS")
    ap.add_argument("--active", action="store_true")
    args = ap.parse_args()
    if args.output_root is None:
        ap.error("set CRISP_OUTPUT_ROOT or pass --output-root")
    while True:
        text = render(Path(args.output_root), args.active)
        print(("\033[2J\033[H" if args.watch else "") + text, flush=True)
        if not args.watch:
            return
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
