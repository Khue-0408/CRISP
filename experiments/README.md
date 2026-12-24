# CRISP v2 experiments: runbook

Everything needed to produce the numbers of the manuscript tables. No result is
stored in this folder. `PRIORITY.md` gives the order and the number of runs,
`HYPOTHESES.md` what each arm tests, `DATASETS_AND_CHECKPOINTS.md` the inputs,
`schemas/OUTPUT_SCHEMAS.md` what every job writes.

Nothing about the cluster is assumed: partition, account, GPU type, time limit and
memory come only from `experiments/slurm/cluster.env`.

## 1. tmux (a session that survives a lost SSH connection)

```bash
command -v tmux || module avail 2>&1 | grep -i tmux      # often already there, or a module
# neither: install in your home directory, no root needed (conda or micromamba)
conda create -y -n tools -c conda-forge tmux && ln -s "$(conda info --base)/envs/tools/bin/tmux" ~/.local/bin/tmux
```

| Do | Keys / command |
|---|---|
| start a session | `tmux new -s crisp` |
| leave it running (detach) | `Ctrl-b` then `d` |
| come back | `tmux attach -t crisp` |
| list sessions | `tmux ls` |
| scroll | `Ctrl-b` then `[`, arrows / PgUp, `q` to leave |

If the cluster has several login nodes, reconnect to the same one (`hostname`):
a tmux session lives on one machine. Slurm jobs do not need tmux; tmux is for the
setup (long downloads) and the monitor.

## 2. One-time setup (login node with internet, inside tmux)

```bash
git clone https://github.com/Khue-0408/CRISP.git ~/CRISP && cd ~/CRISP
cp experiments/slurm/cluster.env.example experiments/slurm/cluster.env
nano experiments/slurm/cluster.env      # account, partition, gres, three CRISP_*_ROOT folders
bash experiments/setup_server.sh
git add experiments/splits/current_crisp && cp <CRISP_ASSET_ROOT>/assets.lock.json experiments/ \
  && git add experiments/assets.lock.json && git commit -m "Freeze split manifests and asset lock" && git push
```

`setup_server.sh` can be rerun; it skips what is done. It (1) builds the Python
environment and checks that PyTorch has Pascal (`sm_60`) kernels, (2) downloads
weights and datasets and records their digests, (3) writes the split manifests
(1305/145 + 100/62/60/380/196), (4) runs the CPU tests. If a download fails, put
the file by hand at the `dest` given in `tools/assets/registry.yaml` and rerun.
Compute nodes never download.

**Do not `git pull`, commit or edit code while jobs are queued or running.** Every
run records the git revision, and a resumed run refuses to continue under another
one (`CRISP_ALLOW_CODE_CHANGE=1` overrides this and is recorded).

## 3. Smoke test (one GPU) -- must print `SMOKE OK`

```bash
set -a; source experiments/slurm/cluster.env; set +a
sbatch ${SLURM_ACCOUNT:+--account=$SLURM_ACCOUNT} --partition="$SLURM_PARTITION" --gres="$SLURM_GRES" \
       experiments/slurm/smoke_train.sbatch
```

It measures peak memory and speed of the heaviest configs on this GPU
(`tools/v2/memory_probe.py`), then trains teacher-free CRISP (E07) for three epochs
with AMP, evaluates the five test sets and runs `tools/v2/check_smoke.py`: finite
losses, solver and mask logs present, digests recorded, and identical hard masks with
the projector on and off (Remark 5.1). Its outputs are never results.

If the probe reports `out of memory` for T01, halve `training.batch_size` and double
`training.grad_accum_steps` in `tools/v2/make_configs.py`, regenerate the configs, and
update the batch size in the paper's teacher-recipe table.

## 4. Run

```bash
python experiments/slurm/submit_matrix.py --tier 0            # dry run
python experiments/slurm/submit_matrix.py --tier 0 --submit
```

| Step | Command | Content |
|---|---|---|
| 1 | `--tier 0 --submit` | T01, T02 (source-only teachers), then the PraNet pilot, seeds 2026-2028. E00 and E07 need no teacher and start at once; the other arms wait for T01/T02 (`afterok`) |
| 2 | `--tier S --submit` | 14 sweep configs x 3 seeds; the locked values reuse the E06/E07 pilot runs |
| 3 | `python tools/v2/select_hyperparameters.py` then `--apply` | picks the values on source validation; commit the result **when the queue is empty** |
| 4 | `--tier 1 --submit` | E00-E09 on U-Net and PraNet, five seeds; finished pilot runs are skipped |
| 5 | `--tier 2 --submit`, `--tier 3 --submit` | teacher provenance and aggregation, corruptions, annotation noise; U-Net++, calibration baselines |

`--max-parallel N` limits the simultaneous tasks of one config, `--only E00 E07`
restricts to some ids. Each config gets one training array (one task per seed) and an
evaluation array that starts when it succeeds. E00, C01, C02 and N01 do not depend on
the sweep (they use none of the swept values) and can fill idle GPUs during steps 1-2:
`--tier 1 --only E00`, `--tier 3 --only C01 C02`, `--tier 2 --only N01`.

## 5. What is saved, and what happens when a job dies

In `$CRISP_OUTPUT_ROOT/checkpoints/<config>/seed_<s>/`:

* `last.pt` -- full state (weights, optimizer, scheduler, scaler), rewritten atomically
  after every epoch, deleted when the run completes;
* `best.pt` -- weights of the epoch chosen on source validation; `final.pt` -- weights of
  the last epoch;
* `train_log.jsonl`, `selection.json`, `run.provenance.json`, `run_complete.json`.

Three minutes before the time limit a job stops and requeues itself, and continues from
`last.pt`. After any other interruption, submit the same tier again: finished runs are
skipped, interrupted ones resume. Batches, augmentation and dropout depend only on
(seed, epoch); on CPU the resumed run is bit-identical to an uninterrupted one
(tested), on GPU it is the same up to the usual non-determinism of CUDA kernels.

## 6. Monitor

```bash
bash experiments/tmux_monitor.sh              # status table + live log + shell
python tools/v2/monitor.py --active           # the table once: epoch, ETA, loss, B-F1, bECE, memory
python tools/v2/plot_curves.py                # PNG curves in $CRISP_OUTPUT_ROOT/curves/
squeue --me;  sacct -X --starttime today --format=JobID,JobName%28,State,Elapsed,ExitCode
```

GPU use and memory of every run are sampled each minute in `$CRISP_OUTPUT_ROOT/gpu/`.
A run stops by itself after 20 non-finite losses.

## 7. From artifacts to the manuscript

```bash
python tools/v2/regime_metrics.py  --metrics-root $CRISP_OUTPUT_ROOT/metrics
python tools/v2/collect_results.py --metrics-root $CRISP_OUTPUT_ROOT/metrics \
       --checkpoints-root $CRISP_OUTPUT_ROOT/checkpoints --out results/results_long.csv
cd tools/v2 && python make_tables.py --results ../../results/results_long.csv \
       --cost ../../cost.json --out <manuscript>/results/results_values.tex
```

Every table cell is filled from `results_long.csv`, whose rows carry the SHA-256 of the
file they came from. Regime metrics (ECE/NLL/Brier by distance to the boundary) need
probability maps, which are stored for E00 and E06 only.
