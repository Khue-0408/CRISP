"""Paired statistics for CRISP v2 (seed-paired and image-paired).

Design choices, stated so that they can be audited:

* Arms are compared **paired by seed** (same seed => same split, same
  initialisation stream, same data order). The unit of replication is the
  seed; with n = 5 seeds the t-interval has 4 degrees of freedom.
* We report the mean paired difference, its sample s.d., a two-sided 95%
  t-interval, Cohen's d_z = mean / s.d., and the per-seed differences
  themselves. With n = 5, a sign test can never reach p < 0.05 (minimum 0.0625)
  and normal-theory intervals rely on approximate normality of the paired
  differences; both facts are reported, not hidden.
* An image-level paired bootstrap on seed-averaged per-image scores is offered
  as a *secondary* analysis. It quantifies variation over test images, not over
  training runs, and must not be presented as a substitute for seed replication.
* A small paired effect is NOT judged against an arm's own marginal s.d.:
  pairing removes shared seed variance, so the paired s.d. is the relevant one.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from typing import Dict, Mapping, Sequence

import numpy as np
from scipy import stats as st


def paired_seed_summary(a: Mapping[int, float], b: Mapping[int, float], level: float = 0.95) -> dict:
    """Effect of arm A over arm B. Only seeds present in both are used."""
    seeds = sorted(set(a) & set(b))
    if len(seeds) < 2:
        raise ValueError("Need at least two shared seeds for a paired summary.")
    d = np.array([a[s] - b[s] for s in seeds], dtype=float)
    n = d.size
    mean = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    tq = float(st.t.ppf(0.5 + level / 2, df=n - 1))
    dz = mean / sd if sd > 0 else (math.inf if mean != 0 else 0.0)
    pos = int((d > 0).sum())
    sign_p = float(st.binomtest(pos, n, 0.5).pvalue) if n > 0 else float("nan")
    return {
        "n_seeds": n, "seeds": seeds, "deltas": d.tolist(),
        "mean": mean, "sd": sd, "se": se,
        "ci_level": level, "ci_lo": mean - tq * se, "ci_hi": mean + tq * se,
        "cohen_dz": dz, "n_positive": pos, "sign_test_p": sign_p,
        "min_attainable_sign_p": float(2 * 0.5 ** n),
    }


def paired_image_bootstrap(a: Mapping[str, float], b: Mapping[str, float], n_boot: int = 10000,
                           level: float = 0.95, seed: int = 0) -> dict:
    """Paired bootstrap over images of (A - B) on seed-averaged per-image scores."""
    ids = sorted(set(a) & set(b))
    if not ids:
        raise ValueError("No shared image ids.")
    d = np.array([a[i] - b[i] for i in ids], dtype=float)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(axis=1)
    lo, hi = np.quantile(boots, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"n_images": int(d.size), "mean": float(d.mean()), "ci_lo": float(lo),
            "ci_hi": float(hi), "ci_level": level, "n_boot": n_boot,
            "unit": "image (secondary analysis; not seed replication)"}


def load_long_csv(path: str) -> list[dict]:
    with open(path) as handle:
        return list(csv.DictReader(handle))


def seed_values(rows: Sequence[dict], exp: str, host: str, dataset: str, metric: str,
                mode: str = "projector_on") -> Dict[int, float]:
    out = {}
    for r in rows:
        if (r["experiment"], r["host"], r["dataset"], r["metric"], r.get("mode", mode)) == \
                (exp, host, dataset, metric, mode):
            out[int(r["seed"])] = float(r["value"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired comparison of two CRISP arms.")
    ap.add_argument("--results", required=True, help="long CSV from collect_results.py")
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--host", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--metric", required=True)
    ap.add_argument("--mode", default="projector_on")
    args = ap.parse_args()
    rows = load_long_csv(args.results)
    a = seed_values(rows, args.a, args.host, args.dataset, args.metric, args.mode)
    b = seed_values(rows, args.b, args.host, args.dataset, args.metric, args.mode)
    print(json.dumps(paired_seed_summary(a, b), indent=2))


if __name__ == "__main__":
    main()
