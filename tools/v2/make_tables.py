"""Generate ``results_values.tex`` for the manuscript from the long results CSV.

The manuscript tables reference cells through ``\\res{<key>}``, ``\\respm{<key>}``
and ``\\rescell{<key>}``. A key that is not defined typesets as an en dash, so an
empty ``results_values.tex`` yields the pending-experiment manuscript, and running
this script after the experiments fills the same tables without editing numbers.

Keys (``<id>`` is the experiments/matrix.yaml identifier, e.g. ``E06``)
  <id>.<host>.<dataset>.<metric>           seed mean
  <id>.<host>.<dataset>.<metric>.sd        sample s.d. over seeds (n >= 2)
  <id>.<host>.<dataset>.<metric>.n         number of seeds
  pair.<A>-<B>.<host>.<dataset>.<metric>.{mean,lo,hi,dz,n}
                                           paired seed summary of A minus B
Datasets: kvasir clinicdb cvc300 colondb etis, plus the per-seed macro means
``seen`` (kvasir, clinicdb) and ``unseen`` (cvc300, colondb, etis); regime
metrics use the pooled unions ``seen``/``unseen`` directly.
Modes: projector-on rows are stored under <id>; projector-off rows under
``<id>off`` (same checkpoint, Section 4.10); post-hoc rows under <id>.

Run directory names ``v2_<ID>_<host>[_<suffix>]`` map to ``<ID>[-<suffix>]``
automatically; ``--alias`` may override individual names.
"""
from __future__ import annotations

import argparse
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

import yaml

from stats import load_long_csv, paired_seed_summary  # type: ignore

DIGITS = {"hd95": 1, "nll": 3, "brier": 4, "bnll": 3, "bbrier": 4, "hd95u": 3, "epoch": 1}
SEEN, UNSEEN = ("kvasir", "clinicdb"), ("cvc300", "colondb", "etis")
HOSTS = ("unetpp", "unet", "pranet", "uacanet", "polyp_pvt")


def fmt(metric: str, value: float) -> str:
    if metric.startswith("reg") and metric.endswith(("nll",)):
        return f"{value:.3f}"
    if metric.startswith("reg") and metric.endswith(("brier",)):
        return f"{value:.4f}"
    return f"{value:.{DIGITS.get(metric, 3)}f}"


def matrix_id(experiment: str, alias: dict) -> str | None:
    if experiment in alias:
        return alias[experiment]
    m = re.match(r"^v2_([A-Z0-9]+)_(" + "|".join(HOSTS) + r")(?:_(.+))?$", experiment)
    if not m:
        return None
    return m.group(1) + (f"-{m.group(3)}" if m.group(3) else "")


def build_groups(rows, alias):
    groups: dict = defaultdict(dict)
    # An arm without a projector (E00-E03, C01, C02, N01, T0x) is evaluated in
    # projector_off mode only: that IS the arm, stored under <id>. "<id>off" is
    # reserved for arms that were also evaluated with the projector on. Decided
    # per arm from test-set rows (train/val rows carry a nominal mode).
    has_projector = {(r["experiment"], r["host"]) for r in rows
                     if r.get("mode") == "projector_on" and r["dataset"] not in ("train", "val")}
    for r in rows:
        exp = matrix_id(r["experiment"], alias)
        if exp is None:
            continue
        mode = r.get("mode", "projector_on")
        if mode == "projector_off":
            if (r["experiment"], r["host"]) in has_projector:
                exp = exp + "off"
        elif mode not in ("projector_on", "posthoc"):
            continue
        value = float(r["value"])
        if not math.isfinite(value):      # e.g. an empty regime: leave the cell undefined
            continue
        groups[(exp, r["host"], r["dataset"], r["metric"])][int(r["seed"])] = value
    # per-seed macro means over the seen / unseen test sets (dataset metrics only)
    for (exp, host, ds, metric) in list(groups):
        if ds != UNSEEN[0] or metric.startswith("reg"):
            continue
        for name, members in (("seen", SEEN), ("unseen", UNSEEN)):
            per = [groups.get((exp, host, d, metric), {}) for d in members]
            seeds = set.intersection(*(set(p) for p in per)) if all(per) else set()
            if seeds and (exp, host, name, metric) not in groups:
                groups[(exp, host, name, metric)] = {
                    s: statistics.mean(p[s] for p in per) for s in sorted(seeds)}
    return groups


def add_sweep_centres(groups, matrix: dict) -> None:
    """The locked value of every sweep is the reference arm itself: reuse its
    pilot-seed runs instead of training an identical configuration twice."""
    pilot = set(matrix["seeds_pilot"])
    for exp in matrix["experiments"]:
        centre = exp.get("centre")
        if not centre:
            continue
        key = f"{exp['id'].replace('-', '')}-{centre['value']}"
        # After select_hyperparameters.py changed a value, the locked reference
        # runs live under LOCKED-<id>.
        locked = f"LOCKED-{centre['same_as']}"
        source = locked if any(k[0] == locked for k in groups) else centre["same_as"]
        for (e, host, ds, metric), by_seed in list(groups.items()):
            if e == source and host in exp["hosts"] and (key, host, ds, metric) not in groups:
                sel = {s: v for s, v in by_seed.items() if s in pilot}
                if sel:
                    groups[(key, host, ds, metric)] = sel


def incomplete_arms(groups) -> list[str]:
    """Arms whose test cells rest on different seed counts across datasets, or on
    fewer seeds than the best-covered cell of the same arm."""
    counts: dict = defaultdict(set)
    for (exp, host, ds, _), by_seed in groups.items():
        if ds in SEEN + UNSEEN:
            counts[(exp, host)].add(tuple(sorted(by_seed)))
    return [f"{e}.{h}: seed sets {sorted(c)}" for (e, h), c in sorted(counts.items())
            if len(c) > 1]


def render(groups, pairs) -> list[str]:
    lines = []
    for (exp, host, ds, metric), by_seed in sorted(groups.items()):
        vals = [by_seed[s] for s in sorted(by_seed)]
        key = f"{exp}.{host}.{ds}.{metric}"
        lines.append(f"\\resdef{{{key}}}{{{fmt(metric, statistics.mean(vals))}}}")
        lines.append(f"\\resdef{{{key}.n}}{{{len(vals)}}}")
        if len(vals) > 1:
            lines.append(f"\\resdef{{{key}.sd}}{{{fmt(metric, statistics.stdev(vals))}}}")
    for a, b in pairs:
        for (exp, host, ds, metric), va in sorted(groups.items()):
            if exp != a or (b, host, ds, metric) not in groups:
                continue
            vb = groups[(b, host, ds, metric)]
            if len(set(va) & set(vb)) < 2:
                continue
            s = paired_seed_summary(va, vb)
            key = f"pair.{a}-{b}.{host}.{ds}.{metric}"
            for part, name in (("mean", "mean"), ("ci_lo", "lo"), ("ci_hi", "hi")):
                lines.append(f"\\resdef{{{key}.{name}}}{{{fmt(metric, s[part])}}}")
            dz = s["cohen_dz"]
            lines.append(f"\\resdef{{{key}.dz}}{{{dz:.2f}}}" if abs(dz) != float("inf")
                         else f"\\resdef{{{key}.dz}}{{$\\infty$}}")
            lines.append(f"\\resdef{{{key}.n}}{{{s['n_seeds']}}}")
    return lines


def cost_lines(groups) -> list[str]:
    """Training-time multiplier E06/E00 from per-epoch wall clock (epochs 36-120),
    paired by seed; latency rows come from benchmark_cost.py (see --cost)."""
    out = []
    for host in HOSTS:
        a = groups.get(("E06", host, "train", "epochsec"), {})
        b = groups.get(("E00", host, "train", "epochsec"), {})
        seeds = sorted(set(a) & set(b))
        if seeds:
            ratio = statistics.mean(a[s] / b[s] for s in seeds)
            out.append(f"\\resdef{{cost.{host}.trainx}}{{{ratio:.2f}$\\times$}}")
    return out


def latency_lines(path: Path) -> list[str]:
    import json
    rep = json.loads(path.read_text())
    if rep.get("smoke_test_cpu"):
        return ["% cost file is a CPU smoke test: latency cells left empty"]
    return [f"\\resdef{{cost.{r['host']}.latency}}{{+{r['latency_overhead_ms']:.2f}\\,ms}}" for r in rep["rows"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--alias", type=Path, default=None)
    ap.add_argument("--pairs", type=Path, default=Path(__file__).with_name("pairs.yaml"))
    ap.add_argument("--cost", type=Path, default=None, help="benchmark_cost.py JSON (GPU)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    alias = yaml.safe_load(args.alias.read_text()) if args.alias else {}
    pairs = yaml.safe_load(args.pairs.read_text()) if args.pairs and args.pairs.exists() else []
    groups = build_groups(load_long_csv(args.results), alias or {})
    matrix_path = Path(__file__).resolve().parents[2] / "experiments" / "matrix.yaml"
    if matrix_path.exists():
        matrix = yaml.safe_load(matrix_path.read_text())
        add_sweep_centres(groups, matrix)
        want = {e["id"]: len(matrix["seeds_full"]) for e in matrix["experiments"]
                if e.get("tier") == 1}
        for (exp, host, ds, metric), by_seed in sorted(groups.items()):
            if ds == "unseen" and metric == "dice" and exp in want and len(by_seed) < want[exp]:
                print(f"WARNING {exp}.{host}: {len(by_seed)}/{want[exp]} seeds")
    for line in incomplete_arms(groups):
        print(f"WARNING uneven seeds {line}")
    lines = ["% GENERATED by code/tools/v2/make_tables.py -- do not edit by hand.",
             f"% source: {args.results}", *render(groups, pairs), *cost_lines(groups)]
    if args.cost is not None:
        lines += latency_lines(args.cost)
    args.out.write_text("\n".join(lines) + "\n")
    print(f"wrote {len(lines) - 2} definitions to {args.out}")


if __name__ == "__main__":
    main()
