# CRISP v2 code audit before the first GPU run (2026-12-24)

Scope: branch `crisp-v2-foundation` (from public `main` 39f2d68) against the
manuscript build of 2026-12-23. Every item below was either fixed and covered by
a test, or is listed as open with the reason. Sections A-G are the record of the first
two passes; section H holds the design decisions taken afterwards and prevails where
they differ. "Verified" means executed here;
nothing in this document is an experimental result.

How it was checked: full CPU test suite; a CPU end-to-end run on synthetic data
with the exact PraNet folder layout (prepare splits -> train E08 U-Net for one
warm-up and one CRISP epoch -> evaluate the five test sets -> regime metrics ->
results collection -> `check_smoke.py`); float16 reproductions of every
tensor path that CUDA autocast reaches. CUDA itself was not available here,
which is why `experiments/slurm/smoke_train.sbatch` exists.

## A. Defects that would have invalidated GPU runs (fixed)

| # | Defect | Effect on the cluster | Fix | Test |
|---|---|---|---|---|
| A1 | CRISP task loss used `log(clamp(p))` on a float16 probability. Under CUDA autocast `sigmoid(z)` is exactly 1.0 for z > ~8.3, so `log(1-p) = -inf`. | Every CRISP-phase step non-finite; GradScaler silently skips the step; from epoch 26 on the student and projector stop learning while the run looks normal. | Cross-entropy in logit space, float32: `softplus(s) - t s`, s = alpha_hat z (exact, gradient alpha_hat(p~ - t) as in Appendix B, no clamp, no saturation). | `test_task_loss_keeps_gradient_for_saturated_logits`, `test_logit_space_bce_matches_probability_bce_and_has_appendix_b_gradient` |
| A2 | Teacher probabilities were float16 under autocast; entropy clamp `1 - 1e-6` rounds to 1.0, `0 * log 0 = NaN`. | `p_T`, hence `t*`, NaN at every pixel (NaN propagates through `w_b ~ 0` too). | Teacher logits returned as float32; aggregation stacks float32. | `test_teacher_aggregation_is_finite_for_float16_saturated_teachers`, `test_crisp_step_is_finite_when_the_host_emits_float16` |
| A3 | Local solver ran in the logit dtype (float16 under autocast). | Bisection to 3e-4 and endpoint sign tests below float16 resolution. | Solver inputs cast to float32. | `test_solver_runs_in_float32_for_float16_logits` |
| A4 | Non-finite losses were not detected. | Silent skipped steps (A1/A2 would have gone unnoticed). | `Trainer` aborts after `training.max_nonfinite_steps` (20) non-finite losses and records the count in `run_complete.json`. | smoke check |
| A5 | PraNet student built with `pretrained=False` and no backbone initialization anywhere. | Every PraNet arm trained Res2Net-50 from random weights: not the published host, and not what the paper describes. | `backbone_init` (strict load into `model.resnet`, digest recorded in the resolved config and provenance); the current protocol refuses to train PraNet or UACANet without it. | `test_pranet_training_requires_imagenet_backbone_init` |
| A6 | Checkpoint selection considered every epoch, including warm-up. | A CRISP checkpoint from epochs 1-25 deploys a projector that was never trained. | `training.selection_min_epoch: 36` for every arm (same rule for all arms); 1 for T01/T02. | `test_selection_ignores_epochs_before_selection_min_epoch` |
| A7 | Generated configs had `train_manifest: null`, `val_manifest: null`, no `source_split.datasets` mapping and no `eval.membership_manifests`. | Every training and every evaluation job fails at start. | Injected by `tools/v2/make_configs.py` (`COMMON`), resolved from `CRISP_SPLIT_DIR` / `CRISP_DATA_ROOT`. | `test_every_v2_config_carries_membership_selection_window_and_init` |
| A8 | No tool produced the manifests or the per-dataset source layout the loader requires (PraNet ships Kvasir-SEG and CVC-ClinicDB merged in one folder). | Blocker. | `tools/data/prepare_polyp_data.py`: layout, stratified seeded split, write-once manifests, count / disjointness / byte-duplicate checks. | `test_prepare_polyp_data_*`, CPU end-to-end |
| A9 | T01/T02 (`uacanet`, `polyp_pvt`) rejected by the current protocol, which admits only U-Net, U-Net++ and PraNet. | Source-only teachers cannot be trained, so E10 cannot run. | Protocol admits them only with `teacher_training.native_loss` and without CRISP/teachers/projector. | `test_teacher_models_train_only_through_teacher_training` |
| A10 | T01/T02 reused the PraNet student recipe (BCE+Dice on the final map, 120 epochs, batch 12). | The manuscript promises the original authors' recipe. | Native losses ported (`modules/teacher_native_losses.py`); recipes from the vendored code: UACANet-L Adam 1e-4, poly 0.9, 240 epochs, batch 32, value clip 0.5, fp32; Polyp-PVT AdamW 1e-4, wd 1e-4, 100 epochs, batch 16, value clip 0.5, constant LR. | `test_uacanet_native_loss_matches_vendored_baseline`, `test_teacher_configs_use_native_recipes` |
| A11 | Teacher-free arms (E01, E02, E07, E08) loaded both teachers anyway and listed them in provenance. | Those arms fail without teacher files; GPU memory and time wasted; provenance wrongly lists teachers. | Teachers are built only when `method.use_teachers` is true; provenance records none otherwise. | CPU end-to-end (E08) |
| A12 | Slurm skipped a run as "complete" when `best.pt` existed, but `best.pt` is written from the first eligible epoch. | A preempted run would be reported as finished and evaluated. | `run_complete.json` written after the last epoch; train/eval wrappers check it. | `test_selection_ignores_*` |
| A13 | `cluster.env` variables were sourced but not exported. | Hydra `oc.env` could not see `CRISP_SOURCE_TEACHER_*`; E10 fails. | `set -a` around the source. | -- |
| A14 | Tier-2 submission launched E10 at the same time as T01/T02. | E10 fails immediately (no teacher checkpoint). | `submit_matrix.py` chains `afterok` on dependencies submitted together, or requires their `run_complete.json`. | dry run |
| A15 | U-Net++ task-only arm missing: Tables 5-6 report "+ scaling, task-only" for U-Net++. | Two table rows could never be filled. | `E04` added for `unetpp` (tier 3). | config test |
| A16 | The third teacher planned for E12/E13 has no released code or weights. | E12/E13 impossible as specified. | Replaced by T03 (D3, H4). | -- |

## B. Waste and robustness (fixed)

* Disk: candidate checkpoints were kept for every epoch inside the B-F1 window
  and periodic checkpoints every 10 epochs (PraNet ~130 MB each, roughly 300
  runs). Dead candidates are now deleted during training.
* Hydra run directories now go to `$CRISP_OUTPUT_ROOT/hydra/<job>_<task>`
  instead of `outputs/<date>/<time>` in the repository (array tasks starting
  in the same second shared one directory).
* Compute nodes never download: `_env.sh` verifies `assets.lock.json`
  (`fetch_assets.py --verify`) and refuses to start without the split manifests.
* Amortization gap `|alpha_hat - alpha*|` (rho-weighted and w_b-weighted) is
  logged for every projector arm, including task-only E04 (solver run under
  `no_grad`, never in the loss), and collected as `gaprho`, `gapwb`.

## C. Weights and data (`tools/assets/`)

`registry.yaml` lists every external artifact, its sources (mirrors tried in
order), destination and digest policy; `fetch_assets.py` downloads, verifies,
places (including the `1_baseline/Polyp-PVT/pretrained_pth/pvt_v2_b2.pth` link
that Polyp-PVT's constructor needs) and writes `assets.lock.json` and
`assets.env`.

| Asset | Used by | Digest policy | Checked here |
|---|---|---|---|
| Res2Net-50 v1b 26w4s ImageNet | every PraNet arm, T01, T03 | sha256 prefix `3cf99910` | host not reachable from this sandbox; same key set for PraNet and UACANet backbones (524 keys) verified |
| PVTv2-b2 ImageNet | Polyp-PVT teacher (public and T02) | full sha256 `80711cd1...ede4d` | downloaded from the GitHub release, 332/332 keys load |
| UACANet-L public checkpoint | E10 only | trust on first use | link from the authors' README (archive on SharePoint) |
| Polyp-PVT public checkpoint | E10 only | trust on first use | Google Drive folder from the authors' README |
| PraNet TrainDataset / TestDataset | everything | trust on first use | Google Drive ids from the PraNet README |
| PraNet-19 (optional) | evaluator sanity check only | trust on first use | -- |

Trust on first use means the first download's digest is written to the lock and
every later check, and every run's provenance, must reproduce it. Commit a copy
of the lock (`experiments/assets.lock.json`) after the first fetch.

## D. Decisions that change the manuscript (must be reflected in the text)

* **D1 selection window.** Section 6.6: "among epochs 36-120 whose B-F1 is
  within 0.002 of the best ..." (all arms). Teachers T01/T02: all epochs.
* **D2 initialization.** Section 6.2: "PraNet's Res2Net-50 backbone is
  initialized from ImageNet weights; U-Net and U-Net++ are trained from random
  initialization."
* **D3 third teacher.** E12/E13 use three source-only teachers T01, T02 and T03
  (PraNet, E00 recipe, seed 2031, used by no student); see H4.
* **D4 teacher recipes.** Section 6.2 / Appendix E: state what is kept from each
  original recipe (loss, optimizer, schedule, epochs, batch, clipping) and what
  is replaced by the shared pipeline (augmentation; Polyp-PVT's multi-scale
  loop; UACANet's 300-iteration warm-up).
* **D5 E09 wording.** lambda = 0 removes the teacher and the boundary weighting
  of the cross-entropy; the identity term (1 - w_b) and the amortization mask
  rho still use w_b. Say so where E09 is defined.
* **D6 amortization gap.** Section 5.7 says the gap "is measured": add a
  "gap" column (rho-weighted |alpha_hat - alpha*|, E04/E05/E06) to Table 15.
* **D7 cross-entropy.** Eq. (10) is implemented exactly in logit space; the
  clamp to [1e-6, 1 - 1e-6] applies to the NLL metric only (Section 6.4), not to
  the training loss.

## E. Open items (not blocking the pilot)

* T01/T02 quality: they must be competitive teachers. Compare their source-validation
  metrics with the E00 students. No target data may be used for this decision.
* Every log line is emitted twice (Hydra's handler and ours). Cosmetic.
* `collect_results.py` does not follow symlinked run directories (`rglob`).
* Second task (X01) remains protocol-only.

## G. Second audit (2026-12-24): defects found after the first pass, fixed

| # | Defect | Effect | Fix |
|---|---|---|---|
| G1 | `make_tables.py` stored every `projector_off` row under `<id>off`, but arms without a projector are evaluated only in that mode. | E00-E03, C01, C02, N01 and the contrasts E06-E00, E04-E03, E03-E02, E03-E01, E07-E02, N02-N01 missing from the generated tables. The old test did not see it because its fixture gave E00 a `projector_on` file. | The mode of an arm is decided per arm. |
| G2 | `experiment_name` of T01/T02 differed from the config name. | Their evaluation jobs fail. | Names equal config names (tested for all configs). |
| G3 | `fetch_assets.py --verify` rewrote the lock from every array task and ignored assets missing from the lock. | Possible corrupted lock; a missing weight passes verification. | `--verify` is read-only and fails on missing entries; the lock is replaced atomically. |
| G4 | `environment.yml` lacked `easydict`, `opencv`, `tqdm`, all imported by the vendored UACANet. | Every run with the default pool fails in the conda environment. | Added; `setup_server.sh` imports them and also refuses a CPU-only PyTorch build. |
| G5 | Probability maps saved as float16 probabilities. | p > 0.99976 becomes 1: regime NLL inflated for confident false positives only. | float16 logits (same size). |
| G6 | `posthoc_calibrate.py` did not use the test manifests; its job accepted unfinished checkpoints. | C03/C04 could be scored on other images than the remaining arms. | Shared membership helper and validation; `run_complete.json` required. |
| G7 | E09 (lambda = 0) loaded both teachers although t* = y. | Wasted GPU time, teachers in provenance. Results unaffected. | `use_teachers: false`, `boundary_hard`. |
| G8 | Results of unfinished runs were collected; T01/T02 host reported as `unknown`. | Partial diagnostics in Table 15. | `run_complete.json` required; hosts added. |
| G9 | The locked value of each sweep duplicated E06 (or E07). | 7 configs x 3 seeds = 21 redundant trainings. | Not submitted; tables reuse the pilot seeds of the reference. |
| G10 | Evaluation of the pilot seeds is requested again by tier 1, but artifacts are write-once. | 18 failed evaluation tasks. | Finished evaluations are skipped, interrupted ones moved aside. |
| G11 | Endpoint saturation logged as an image mean. | Dominated by interior pixels; cannot be recovered after training. | `sat_lo_wb`, `sat_hi_wb` (w_b-weighted) logged and collected. |
| G12 | In-window candidate checkpoints kept after training. | Up to about 11 GB per PraNet run. | Deleted once `best.pt` exists. |
| G13 | `submit_matrix.py` did not read `CRISP_OUTPUT_ROOT` from `cluster.env`; `--parsable` may append `;cluster`. | Finished dependencies not found. | Fixed. |
| G14 | PVTv2-b2 digest not recorded for T02. | Provenance gap. | `backbone_init` with pinned SHA-256; missing keys are an error. |

BWCR (C02) losses are now computed in float32 like all others. This is
consistency, not an overflow fix: `sum` and `pow` already run in float32 under
CUDA autocast.

Correction to A11/B: E04 runs with `beta = 0`, so the explicit term enters the
loss multiplied by zero; it has no gradient, but it is not absent from the graph.

## H. Third pass (2026-12-24): decisions implemented in code, configs, tests and text

| # | Decision | Implementation | Test |
|---|---|---|---|
| H1 | Source-only teachers T01/T02 are the default pool of the whole matrix; public teachers appear in E10 only. | `teacher_pool/crisp_source_only.yaml`, `crisp_public.yaml`; tier 0 starts with T01/T02. T01 uses batch 16 with two accumulated micro-batches for the 32 of the original recipe (batch normalization sees 16). | `test_every_teacher_arm_uses_source_only_teachers_except_the_public_reference`, `test_gradient_accumulation_equals_the_large_batch` |
| H2 | Order: teachers, pilot, sweep, tier 1. Locked sweep values reuse the pilot. | Tiers `0, S, 1, 2, 3`; `select_hyperparameters.py` applies a changed value to every CRISP arm and moves the outdated pilot runs aside. | `test_sweep_selection_*` |
| H3 | E05 keeps the identity term. Only BCE and Dice see a detached alpha. Before, nothing constrained alpha where w_b = 0, so E05 differed from E06 in two ways. | `trainer.py` | `test_every_scaling_arm_anchors_alpha_where_the_boundary_weight_is_zero` |
| H4 | E12/E13 run on U-Net and are compared with E06 on U-Net, because T03 is a PraNet and would share the architecture of a PraNet student. | matrix, configs | same as H1 |
| H5 | CVC-ClinicDB is split by video: whole sequences in validation, exactly 55 frames. | `prepare_polyp_data.py`, `data/clinicdb_sequences.csv` | `test_prepare_polyp_data_*` |
| H6 | C04 is CRISP's own projector head on (F_b, z) of the frozen E00, identity start, weight decay, light identity prior; epochs chosen by 5-fold CV on the 145 validation images (videos kept together), then a refit on all of them. | `modules/posthoc_projector.py` | `test_posthoc_*` |
| H7 | Interrupted runs resume from the last epoch instead of restarting. | per-epoch seeding, `last.pt`, self-requeue before the time limit | `test_resumed_run_equals_the_uninterrupted_run` |
| H8 | PyTorch pinned to 2.7.1: newer default wheels have no Pascal kernels, so they cannot run on a P100. | `requirements.txt`, check in `setup_server.sh`, real convolution in `_env.sh` | `test_pinned_pytorch_supports_the_p100` |

Limits to state in the paper:

* The 62-image seen test of CVC-ClinicDB is a frame-level sample of the same 29 videos.
  Splitting by video removes train/validation leakage, not train/test overlap; the
  overlap is counted in `SPLITS.json`. The unseen sets are not affected.
* The original Polyp-PVT training script selects its checkpoint on test folders. Whether
  the released checkpoint came from it cannot be verified; T02 does not do this.

Open analysis code (needed before arXiv, not before training): a command line for the
image-level bootstrap; the amortization gap at `best.pt` on source validation.

## F. Order of operations on the cluster

1. `bash experiments/setup_server.sh` (login node) -> commit
   `experiments/splits/current_crisp/` and the asset lock.
2. `sbatch ... experiments/slurm/smoke_train.sbatch` -> must print `SMOKE OK`.
3. `python experiments/slurm/submit_matrix.py --tier 0 --submit`, then S, 1, 2, 3
   (`experiments/README.md`).
