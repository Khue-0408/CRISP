"""Collect evaluation artifacts into one long CSV (the single metric source).

Walks ``<metrics_root>/<experiment>/seed_<seed>/**/<mode>.json`` written by
``crisp.scripts.evaluate`` and emits rows
``experiment,host,seed,dataset,mode,metric,value,source_file,source_sha256``.
Every manuscript number is generated from this CSV by ``make_tables.py``; no
number is typed by hand.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

DATASET_KEYS = {"kvasir-seg": "kvasir", "kvasir": "kvasir", "cvc-clinicdb": "clinicdb",
                "clinicdb": "clinicdb", "cvc-300": "cvc300", "cvc300": "cvc300",
                "cvc-colondb": "colondb", "colondb": "colondb", "etis": "etis", "val": "val"}
METRIC_KEYS = {"dice": "dice", "iou": "iou", "boundary_f1": "bf1", "hd95": "hd95",
               "bece": "bece", "ece": "ece", "nll": "nll", "brier": "brier",
               "boundary_nll": "bnll", "boundary_brier": "bbrier", "off_bece": "offbece",
               "hd95_undefined": "hd95u"}
HOSTS = ("unetpp", "unet", "pranet", "uacanet", "polyp_pvt")


def host_of(experiment: str) -> str:
    for h in HOSTS:
        if re.search(rf"(^|_){h}(_|$)", experiment):
            return h
    return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics-root", type=Path, required=True)
    ap.add_argument("--checkpoints-root", type=Path, default=None,
                    help="optional: training run root (train_log.jsonl, selection.json)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = []

    def add(path, experiment, seed, dataset, mode, payload):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        for key, value in payload.items():
            if key in METRIC_KEYS and isinstance(value, (int, float)):
                rows.append({"experiment": experiment, "host": host_of(experiment), "seed": seed,
                             "dataset": dataset, "mode": mode, "metric": METRIC_KEYS[key],
                             "value": value, "source_file": str(path), "source_sha256": digest})

    def run_of(path):
        m = re.search(r"/([^/]+)/seed_(\d+)/", str(path))
        return (m.group(1), int(m.group(2))) if m else (None, None)

    # 1) evaluate.py outputs: <dataset>/projector_{on,off}.json
    for path in sorted(args.metrics_root.rglob("projector_*.json")):
        if path.name.endswith(".provenance.json"):
            continue
        experiment, seed = run_of(path)
        if experiment is None:
            continue
        dataset = DATASET_KEYS.get(path.parent.name.lower(), path.parent.name.lower())
        add(path, experiment, seed, dataset, path.stem, json.loads(path.read_text()))
    # 2) posthoc_calibrate.py outputs on frozen checkpoints: <dataset>_posthoc_<method>.json
    for path in sorted(args.metrics_root.rglob("*_posthoc_*.json")):
        experiment, seed = run_of(path)
        if experiment is None:
            continue
        ds = path.name.split("_posthoc_")[0]
        add(path, experiment, seed, DATASET_KEYS.get(ds.lower(), ds.lower()), "posthoc",
            json.loads(path.read_text()))
    # 3) regime_metrics.py outputs: regimes.<mode>.<seen|unseen>.json
    for path in sorted(args.metrics_root.rglob("regimes.*.json")):
        experiment, seed = run_of(path)
        if experiment is None:
            continue
        _, mode, split, _ = path.name.split(".")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        for regime, scores in json.loads(path.read_text()).items():
            if regime.startswith("_"):
                continue
            if regime == "robustness":
                for name, value in scores.items():
                    rows.append({"experiment": experiment, "host": host_of(experiment), "seed": seed,
                                 "dataset": split, "mode": mode, "metric": name.replace("_", ""),
                                 "value": value, "source_file": str(path), "source_sha256": digest})
                continue
            for score in ("ece", "nll", "brier"):
                rows.append({"experiment": experiment, "host": host_of(experiment), "seed": seed,
                             "dataset": split, "mode": mode, "metric": f"reg{regime.replace('_', '')}{score}",
                             "value": scores[score], "source_file": str(path), "source_sha256": digest})
    # 4) training-side records: amortization-mask and solver diagnostics averaged
    #    over the CRISP phases, and the source-validation selection record.
    if args.checkpoints_root is not None:
        diag_keys = {"mask/excluded_weight_fraction": "maskw", "mask/excluded_support_fraction": "masks",
                     "mask/excluded_pixel_fraction": "maskp", "solver/sat_lo": "satlo",
                     "solver/sat_hi": "sathi", "solver/bisection_pixels": "bisect",
                     "solver/sat_lo_wb": "satlowb", "solver/sat_hi_wb": "sathiwb",
                     "solver/gap/rho_weighted_abs": "gaprho", "solver/gap/boundary_abs": "gapwb",
                     "epoch_seconds": "epochsec"}
        def finished(path):
            # An interrupted run has a partial log and a provisional selection.
            if (path.parent / "run_complete.json").is_file():
                return True
            print(f"SKIP unfinished run {path.parent}")
            return False

        for path in sorted(args.checkpoints_root.rglob("train_log.jsonl")):
            if not finished(path):
                continue
            experiment, seed = run_of(path)
            if experiment is None:
                continue
            recs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            train = [r for r in recs if r.get("split") == "train"]
            recs = [r for r in train if str(r.get("phase", "")).startswith(("phase_ii", "phase_iii"))]
            # wall-clock per epoch over the same epoch range for every arm (36-120),
            # so CRISP and baseline runs are timed on comparable epochs
            timed = [r for r in train if int(r.get("epoch", 0)) >= 36 and "epoch_seconds" in r]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            for key, short in diag_keys.items():
                vals = [r[key] for r in (timed if key == "epoch_seconds" else recs) if key in r]
                if vals:
                    rows.append({"experiment": experiment, "host": host_of(experiment), "seed": seed,
                                 "dataset": "train", "mode": "projector_on", "metric": short,
                                 "value": sum(vals) / len(vals), "source_file": str(path),
                                 "source_sha256": digest})
        for path in sorted(args.checkpoints_root.rglob("selection.json")):
            if not (path.parent / "run_complete.json").is_file():
                continue
            experiment, seed = run_of(path)
            if experiment is None:
                continue
            sel = json.loads(path.read_text())
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            for key, short in (("val_boundary_f1", "bf1"), ("val_bece", "bece"), ("val_dice", "dice"),
                               ("selected_epoch", "epoch")):
                rows.append({"experiment": experiment, "host": host_of(experiment), "seed": seed,
                             "dataset": "val", "mode": "projector_on", "metric": short,
                             "value": sel[key], "source_file": str(path), "source_sha256": digest})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        fields = ["experiment", "host", "seed", "dataset", "mode", "metric", "value",
                  "source_file", "source_sha256"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
