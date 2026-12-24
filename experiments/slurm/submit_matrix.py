"""Submit (or, by default, print) Slurm jobs for a tier of the v2 matrix.

    python experiments/slurm/submit_matrix.py --tier 0            # dry run
    python experiments/slurm/submit_matrix.py --tier 0 --submit   # teachers + pilot
    python experiments/slurm/submit_matrix.py --tier S --submit   # sweeps
    python experiments/slurm/submit_matrix.py --tier 1 --submit   # factorial
    ... --only T01 T02     restrict to some matrix ids
    ... --max-parallel 2   at most two seeds of one config at a time

Teacher dependencies are read from the configs: an arm that needs T01/T02 waits
for them (afterok); teacher-free arms start at once.

Each config gets one training array (one task per seed) and one dependent
evaluation array (afterok). Resource flags come from cluster.env only.
"""
from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def cluster_env() -> dict[str, str]:
    env: dict[str, str] = {}
    path = HERE / "cluster.env"
    if path.exists():
        for line in path.read_text().splitlines():
            m = re.match(r'^(\w+)="?([^"#]*)"?', line.strip())
            if m:
                env[m.group(1)] = os.path.expandvars(m.group(2).strip())
    return env


def sbatch(cmd: list[str]) -> str:
    """Submit and return the bare job id (``--parsable`` may append ``;cluster``)."""
    return subprocess.check_output(cmd, text=True, cwd=ROOT).strip().split(";")[0]


def cluster_flags(env: dict[str, str]) -> list[str]:
    flags = []
    for key, flag in (("SLURM_ACCOUNT", "--account"), ("SLURM_PARTITION", "--partition"),
                      ("SLURM_GRES", "--gres"), ("SLURM_TIME", "--time"),
                      ("SLURM_CPUS", "--cpus-per-task"), ("SLURM_MEM", "--mem")):
        if env.get(key):
            flags.append(f"{flag}={env[key]}")
    return flags


def configs_for(exp: dict) -> list[str]:
    """Generated configs of one matrix entry, restricted to its hosts.

    A host must match a whole name component: ``unet`` must not select
    ``unetpp`` (``v2_E00_unetpp`` starts with ``v2_E00_unet``).
    """
    index = (ROOT / "configs/experiment/v2/INDEX.txt").read_text().split()
    stem = f"v2_{exp['id']}".replace("-", "")
    hosts = exp.get("hosts", [])

    def host_match(c: str) -> bool:
        return any(c == f"{stem}_{h}" or c.startswith(f"{stem}_{h}_") for h in hosts)

    return [c for c in index if c == stem or host_match(c)]


TEACHER_RUNS = {"crisp_source_only": ("T01", "T02"),
                "crisp_m3_source_only": ("T01", "T02", "T03"), "crisp_public": ()}
TEACHER_CONFIG = {"T01": ("v2_T01_uacanet", 2026), "T02": ("v2_T02_polyp_pvt", 2026),
                  "T03": ("v2_T03_pranet", 2031)}


def teachers_needed(config: str) -> tuple[str, ...]:
    """Matrix ids of the teacher runs a generated config loads (empty if teacher-free)."""
    cfg = yaml.safe_load((ROOT / "configs/experiment/v2" / f"{config}.yaml").read_text())
    if not (cfg.get("method") or {}).get("use_teachers"):
        return ()
    pool = next(d["/teacher_pool"] for d in cfg["defaults"] if isinstance(d, dict) and "/teacher_pool" in d)
    return TEACHER_RUNS[pool]


def resolve_dependencies(config: str, submitted: dict[str, list[str]],
                         out_root: str) -> tuple[list[str], list[str]]:
    """Slurm job ids to wait for, and teachers that are neither queued nor finished."""
    job_ids: list[str] = []
    missing: list[str] = []
    for teacher in teachers_needed(config):
        name, seed = TEACHER_CONFIG[teacher]
        if out_root and (Path(out_root) / "checkpoints" / name / f"seed_{seed}" / "run_complete.json").is_file():
            continue
        if teacher in submitted:
            job_ids += submitted[teacher]
        else:
            missing.append(teacher)
    return job_ids, missing


def queued_jobs() -> dict[str, str]:
    """name -> job id of this user's queued or running training arrays (from any call)."""
    try:
        text = subprocess.check_output(["squeue", "--me", "-h", "-o", "%j|%F"], text=True)
    except (OSError, subprocess.CalledProcessError):
        return {}
    return dict(line.split("|", 1) for line in text.splitlines() if "|" in line)


POSTHOC = {"posthoc_global_ts": "ts", "posthoc_projector": "posthoc_projector"}


def main() -> None:
    (ROOT / "logs" / "slurm").mkdir(parents=True, exist_ok=True)   # Slurm does not create it
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", required=True, help="0, S, 1, 2 or 3")
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these matrix ids")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--max-parallel", type=int, default=0, help="Slurm array throttle per config")
    args = ap.parse_args()
    matrix = yaml.safe_load((ROOT / "experiments/matrix.yaml").read_text())
    env_file = cluster_env()
    flags = cluster_flags(env_file)
    submitted: dict[str, list[str]] = {}   # matrix id -> train job ids submitted now
    queued = queued_jobs()
    for teacher, (name, _) in TEACHER_CONFIG.items():   # teachers queued by an earlier call
        if f"train-{name}" in queued:
            submitted[teacher] = [queued[f"train-{name}"]]
    throttle = f"%{args.max_parallel}" if args.max_parallel > 0 else ""
    out_root = os.environ.get("CRISP_OUTPUT_ROOT") or env_file.get("CRISP_OUTPUT_ROOT", "")
    for exp in matrix["experiments"]:
        if str(exp.get("tier")) != args.tier.upper() or (args.only and exp["id"] not in args.only):
            continue
        if exp.get("status") == "protocol_only":
            print(f"# {exp['id']}: protocol only, nothing to submit")
            continue
        if exp.get("base") == "eval_projector_off":
            print(f"# {exp['id']}: no new job. eval_array.sbatch already writes projector_on AND "
                  f"projector_off metrics for every {exp['eval_only_on']} checkpoint.")
            continue
        if exp.get("base") in POSTHOC:
            frozen = exp["eval_only_on"]
            for cfg in configs_for({"id": frozen, "hosts": exp["hosts"]}):
                seeds = matrix["seeds_full"]
                env = (f"CONFIG_NAME={cfg},METHOD={POSTHOC[exp['base']]},TAG={exp['id']},"
                       f"SEEDS={' '.join(map(str, seeds))}")
                cmd = ["sbatch", "--parsable", f"--array=0-{len(seeds) - 1}", f"--export=ALL,{env}",
                       *flags, str(HERE / "posthoc_array.sbatch")]
                if args.submit:
                    print(f"{exp['id']} on {cfg}: posthoc job {sbatch(cmd)}")
                else:
                    print(" ".join(shlex.quote(x) for x in cmd) + f"   # requires finished {cfg} checkpoints")
            continue
        if exp.get("members"):          # the pilot gate re-uses tier-1 configs with 3 seeds
            targets = [c for m in exp["members"] for c in configs_for({"id": m, "hosts": exp["hosts"]})]
            seeds = matrix["seeds_pilot"]
        else:
            targets = configs_for(exp)
            if exp.get("centre"):       # identical to the reference arm: never trained twice
                skip = f"v2_{exp['id'].replace('-', '')}_{exp['hosts'][0]}_{exp['centre']['value']}"
                targets = [c for c in targets if c != skip]
                print(f"# {skip}: same configuration as {exp['centre']['same_as']} (pilot seeds reused)")
            seeds = matrix["seeds_pilot"] if exp.get("seeds") == "pilot" else exp.get("seeds", matrix["seeds_full"])
        for cfg in targets:
            env = f"CONFIG_NAME={cfg},SEEDS={' '.join(map(str, seeds))}"
            dependency, missing = resolve_dependencies(cfg, submitted, out_root)
            if missing:
                print(f"# SKIP {cfg}: needs {', '.join(missing)}, neither queued nor finished "
                      f"(run_complete.json) under $CRISP_OUTPUT_ROOT")
                continue
            if f"train-{cfg}" in queued:
                print(f"# SKIP {cfg}: already queued as job {queued[f'train-{cfg}']}")
                continue
            array = f"--array=0-{len(seeds) - 1}{throttle}"
            train = ["sbatch", "--parsable", f"--job-name=train-{cfg}", array, f"--export=ALL,{env}", *flags,
                     str(HERE / "train_array.sbatch")]
            if not args.submit:
                if dependency:
                    train.insert(2, "--dependency=afterok:" + ":".join(dependency))
                submitted.setdefault(exp["id"], []).append(f"<{cfg}>")
                print(" ".join(shlex.quote(x) for x in train))
                print(f"  -> then eval_array.sbatch with --dependency=afterok:<train_job_id> ({cfg})")
                continue
            if dependency:
                train.insert(2, "--dependency=afterok:" + ":".join(dependency))
            job = sbatch(train)
            submitted.setdefault(exp["id"], []).append(job)
            subprocess.check_call(["sbatch", f"--job-name=eval-{cfg}", array, f"--dependency=afterok:{job}",
                                   f"--export=ALL,{env}", *flags, str(HERE / "eval_array.sbatch")], cwd=ROOT)
            print(f"{cfg}: train {job} + dependent eval submitted")


if __name__ == "__main__":
    main()
