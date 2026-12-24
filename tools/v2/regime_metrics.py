"""Regime-resolved calibration from saved probability maps.

Definitions (identical for every method; evaluation-only use of target labels):

* w_b(u) = exp(-d(u, dy)^2 / (2 sigma_b^2)), sigma_b = 6 px at 352 x 352.
* Boundary support Omega_b: per image, the top q = 20% pixels by w_b
  (ties broken by index) -- identical to the bECE support.
* Interior foreground:  y = 1 and d(u, dy) > r_far.
* Off-boundary background: y = 0 and d(u, dy) > r_far.
* Near-boundary band: every remaining pixel. r_far = 3 sigma_b = 18 px.
  The four regimes partition each image (Omega_b takes precedence).
* Confidence c = max(p, 1-p); correctness = 1[1{p >= 0.5} = y].
* ECE: identical to the evaluator's bECE reducer -- confidence c binned into
  15 equal-width bins on [0, 1] (left-closed, last bin closed; only bins above
  0.5 can be populated), pixels POOLED over all images of the evaluated set,
  sum_k |B_k|/N |acc_k - conf_k|.
* NLL and Brier: pooled pixel means; p clamped to [1e-6, 1 - 1e-6] for NLL only.
* Seen -> unseen degradation: per seed, pooled ECE on the union of unseen test
  sets minus pooled ECE on the union of seen test sets; reported as seed mean.

Because pooling is over a *union*, a regime ECE can legitimately differ from
every per-dataset bECE; the previous manuscript did not state its pooling,
which made such values impossible to check.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from crisp.modules.boundary import compute_boundary_weight, compute_distance_to_boundary

N_BINS, Q, R_FAR, SIGMA_B, CLAMP = 15, 0.20, 18.0, 6.0, 1e-6


def regime_masks(mask: np.ndarray) -> dict:
    m = torch.from_numpy(mask.astype(np.float32))[:, None]
    wb = compute_boundary_weight(m, sigma_b=SIGMA_B, mode="gaussian_soft_field")[:, 0].numpy()
    d = compute_distance_to_boundary(m)[:, 0].numpy()
    n, h, w = mask.shape
    k = max(1, int(h * w * (Q * 100.0) / 100.0))  # same rounding as metrics.calibration
    boundary = np.zeros_like(mask, dtype=bool)
    flat = wb.reshape(n, -1)
    idx = np.argsort(-flat, axis=1, kind="stable")[:, :k]
    np.put_along_axis(boundary.reshape(n, -1), idx, True, axis=1)
    interior = (mask == 1) & (d > R_FAR) & ~boundary
    off = (mask == 0) & (d > R_FAR) & ~boundary
    near = ~(boundary | interior | off)
    return {"boundary": boundary, "near": near, "interior": interior, "off_boundary": off}


def pooled_scores(p: np.ndarray, y: np.ndarray) -> dict:
    p = p.astype(np.float64)
    y = y.astype(np.float64)
    if p.size == 0:
        return {"ece": float("nan"), "nll": float("nan"), "brier": float("nan"), "n_pixels": 0}
    conf = np.maximum(p, 1 - p)
    correct = ((p >= 0.5) == (y > 0.5)).astype(np.float64)
    # Same bins as crisp.metrics.calibration.expected_calibration_error:
    # [k/15, (k+1)/15) for k < 14 and [14/15, 1] for the last bin.
    which = np.clip(np.floor(conf * N_BINS).astype(np.int64), 0, N_BINS - 1)
    ece = 0.0
    for k in range(N_BINS):
        sel = which == k
        if sel.any():
            ece += sel.mean() * abs(correct[sel].mean() - conf[sel].mean())
    q = np.clip(p, CLAMP, 1 - CLAMP)
    nll = float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean())
    brier = float(((p - y) ** 2).mean())
    return {"ece": float(ece), "nll": nll, "brier": brier, "n_pixels": int(p.size)}


def bece_grid(probs: np.ndarray, masks: np.ndarray, qs=(0.10, 0.20, 0.30), bins=(10, 15, 20)) -> dict:
    """bECE robustness to the support fraction q and the bin count (pooled)."""
    m = torch.from_numpy(masks.astype(np.float32))[:, None]
    wb = compute_boundary_weight(m, sigma_b=SIGMA_B, mode="gaussian_soft_field")[:, 0].numpy()
    n, h, w = masks.shape
    order = np.argsort(-wb.reshape(n, -1), axis=1, kind="stable")
    out = {}
    for q in qs:
        k = max(1, int(h * w * (q * 100.0) / 100.0))
        sel = np.zeros((n, h * w), dtype=bool)
        np.put_along_axis(sel, order[:, :k], True, axis=1)
        sel = sel.reshape(n, h, w)
        p = probs[sel].astype(np.float64)
        y = masks[sel].astype(np.float64)
        conf = np.maximum(p, 1 - p)
        correct = ((p >= 0.5) == (y > 0.5)).astype(np.float64)
        for nb in bins:
            which = np.clip(np.floor(conf * nb).astype(np.int64), 0, nb - 1)
            ece = sum((which == b).mean() * abs(correct[which == b].mean() - conf[which == b].mean())
                      for b in range(nb) if (which == b).any())
            out[f"bece_q{int(round(q * 100))}_b{nb}"] = float(ece)
    return out


def regime_report(probs: np.ndarray, masks: np.ndarray) -> dict:
    regimes = regime_masks(masks)
    return {name: pooled_scores(probs[sel], masks[sel]) for name, sel in regimes.items()}


SEEN = ("kvasir", "clinicdb", "kvasir-seg", "cvc-clinicdb")
UNSEEN = ("cvc300", "colondb", "etis", "cvc-300", "cvc-colondb")


def _load(files):
    probs, masks = [], []
    for f in files:
        data = np.load(f)
        # evaluate.py stores float16 logits (see probability_to_float16_logit)
        z = data["logits"][:, 0].astype(np.float32)
        probs.append(1.0 / (1.0 + np.exp(-z)))
        masks.append(data["masks"][:, 0])
    return np.concatenate(probs), np.concatenate(masks)


def report_for_run(seed_dir: Path) -> list[Path]:
    """Write regimes.<mode>.<seen|unseen>.json for one evaluated run (one seed)."""
    written = []
    for mode in ("projector_on", "projector_off"):
        files = sorted(seed_dir.rglob(f"{mode}.probs.npz"))
        for split, names in (("seen", SEEN), ("unseen", UNSEEN)):
            sel = [f for f in files if f.parent.name.lower() in names]
            expected = 2 if split == "seen" else 3
            if len(sel) != expected:
                continue        # incomplete evaluation: never pool a partial union
            probs, masks = _load(sel)
            report = regime_report(probs, masks)
            report["robustness"] = bece_grid(probs, masks)
            report["_inputs"] = [str(f) for f in sel]
            out = seed_dir / f"regimes.{mode}.{split}.json"
            out.write_text(json.dumps(report, indent=2))
            written.append(out)
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", nargs="*", type=Path, help="<mode>.probs.npz files from evaluate")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--metrics-root", type=Path, default=None,
                    help="process every <experiment>/seed_<s> directory under this root")
    args = ap.parse_args()
    if args.metrics_root is not None:
        n = 0
        for seed_dir in sorted(args.metrics_root.glob("*/seed_*")):
            n += len(report_for_run(seed_dir))
        print(f"wrote {n} regime reports under {args.metrics_root}")
        return
    if not args.npz or args.out is None:
        ap.error("give npz files and --out, or --metrics-root")
    report = regime_report(*_load(args.npz))
    report["_definition"] = __doc__.split("Definitions")[1].strip()[:2000]
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if not k.startswith("_")}, indent=2))


if __name__ == "__main__":
    main()
