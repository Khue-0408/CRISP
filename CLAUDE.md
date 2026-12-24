# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

CRISP is a research codebase for binary polyp segmentation: a student network plus a small head that predicts a bounded per-pixel inverse temperature `alpha_hat`, trained with boundary-local teacher supervision. The code is at **v2**: the experiment matrix is being rerun and **no v2 result exists yet**. v1 numbers were withdrawn as unverifiable; never cite them or fill in missing results.

## Commands

```bash
python3 -m venv ~/venvs/crisp && source ~/venvs/crisp/bin/activate   # Python 3.10-3.13
pip install -r requirements.txt && pip install -e .

python -m pytest tests -q                                   # all tests (CPU)
python -m pytest tests/test_solver.py -q                    # one file
python -m pytest tests/test_v2_server_readiness.py -q -k resumed  # by name
make lint                                                   # ruff + mypy
make format                                                 # black + ruff --fix (line length 100)
python tools/v2/make_configs.py                             # regenerate configs/experiment/v2/
```

CI (`.github/workflows/ci.yml`) runs `compileall` and an explicit list of test files, not the whole suite; add new gate tests to that list.

Training one run (needs the variables of `experiments/slurm/cluster.env` and the `assets.env` written by `fetch_assets.py`, plus the split manifests created by `experiments/setup_server.sh`):

```bash
python -m crisp.scripts.train --config-path ../../../configs \
  --config-name experiment/v2/v2_E07_pranet seed=2026 \
  output_dir=$CRISP_OUTPUT_ROOT/checkpoints/v2_E07_pranet/seed_2026 ++resume=auto
```

Evaluation is `crisp.scripts.evaluate` with the same config plus `++checkpoint=.../best.pt eval_output_dir=...`. The matrix is submitted to Slurm with `python experiments/slurm/submit_matrix.py --tier 0` (dry run unless `--submit`). `experiments/README.md` is the runbook.

Hydra resolves a relative `--config-path` against `src/crisp/scripts/`, hence `../../../configs`. The Makefile's `train-*`/`eval-*` targets pass `--config-path configs`, which does not resolve to the repo's configs; use the command above or the `scripts/*.sh` wrappers (absolute path).

## Architecture

**Training step** (`Trainer.train_one_step` in `src/crisp/engine/trainer.py` ties the modules together):

1. The student returns `SegmentationOutput(logits, features, aux)`: raw logits `z` and a decoder feature tap.
2. `modules/boundary.py` computes the boundary weight `w_b` from the mask.
3. `method.target_mode` selects the posterior: `boundary_posterior` (frozen teachers, `modules/teacher_posterior.py`), `geometry_posterior` (teacher-free) or `boundary_hard` (`p_T = y`). `modules/posterior_target.py` turns it into `t*`.
4. `models/projector_head.py` predicts `alpha_hat`; `modules/solver.py` computes the detached optimum `alpha*`.
5. `modules/losses.py`: task loss on `alpha_hat * z` + `beta` x amortization loss toward `alpha*`.

Teachers and solver are training-only; deployment is `sigmoid(alpha_hat * z)`. Experiment arms are switches of this one path (`method.*`, `crisp.projection.*`), e.g. `method.projector_grad_source` is `task+amort` (E06, full CRISP), `task` (E04) or `amort` (E05). Baselines, BWCR, margin label smoothing and native teacher training (T01/T02) branch off within the same step.

The schedule is 25 warm-up epochs (baseline loss only), 65 CRISP epochs (first 10 ramp `lambda` and `beta`) and 30 fine-tuning epochs. Checkpoints are therefore selected only from epoch 36 on, on source validation: best B-F1, then among epochs within 0.002 lower bECE, higher mDice, earliest epoch.

**Models.** `registry.py` builds models by `model.name` (or `class_path`). Several adapters in `src/crisp/models/` import vendored upstream code from `1_baseline/`, whose repos all use a top-level package called `lib`; import them only through `isolated_baseline_import` (`models/baseline_imports.py`). A CRISP host must expose `decoder_channels`.

**Protocol guard.** Configs with `protocol_profile: current_crisp` are checked by `src/crisp/protocol.py`: explicit train/val and per-test-set manifests with exact counts, the five canonical dataset names (`Kvasir-SEG`, `CVC-ClinicDB`, `CVC-300`, `CVC-ColonDB`, `ETIS`), ImageNet `backbone_init` for PraNet, UACANet and Polyp-PVT. Failures are deliberate; fix the inputs rather than relaxing the guard. Configs without the marker (`taskA_*`, `task_local_*`) are legacy or local debugging.

**Experiment pipeline.** `experiments/matrix.yaml` -> `tools/v2/make_configs.py` -> `configs/experiment/v2/*.yaml` -> `submit_matrix.py` -> run artifacts -> `collect_results.py` -> `make_tables.py`. Run artifacts are write-once and linked by SHA-256 through `utils/provenance.py`; `run_complete.json`, not `best.pt`, marks a finished run.

## Constraints

- Do not hand-edit `configs/experiment/v2/`: change the matrix, the base config or `make_configs.py`, then regenerate. `tests/test_v2_tools.py` also regenerates these files in place. Exceptions: `v2_T01_uacanet.yaml` and `v2_T02_polyp_pvt.yaml` are not produced by the generator (despite their `GENERATED` header), so edit them directly.
- Compute losses, targets and the solver in float32 with cross-entropy in logit space. Under AMP, float16 probabilities saturate and silently stop training (`docs/CODE_AUDIT_v2.md`, A1-A3).
- `alpha_hat` stays positive and bounded so that the hard mask at 0.5 is identical with the projector on and off. The solver uses detached, stabilized logits; the forward path uses raw `z`.
- Every choice (checkpoint, hyperparameter, teacher quality) uses source validation only, never the test sets.
- Teacher-free arms must not load teachers. The default pool is the source-only T01/T02; public teacher checkpoints are for E10 only.
- RNGs are reseeded from `(seed, epoch)`, so resumed runs replay the same batches and arms can be paired by seed. Preserve this when touching data loading or augmentation.
- Do not change code, commit or pull while jobs are queued or running: runs record the git SHA and refuse to resume under another one.
- Keep PyTorch at 2.7.1: the target cluster may use P100 GPUs, which newer default wheels do not support.
- `tests/test_public_release.py` checks wording in public files: write `U-Net++` for the model, and do not put Google Drive links in the README, docs, configs, scripts, `src` or tests.

## Where decisions are recorded

`docs/CODE_AUDIT_v2.md` lists past defects and design decisions (section H prevails over earlier sections); `experiments/HYPOTHESES.md` says what each arm tests; `experiments/PRIORITY.md` gives tiers and stop rules; `experiments/DATASETS_AND_CHECKPOINTS.md` covers splits and weights. `docs/method.md` maps the method's symbols to modules.
