# Output schemas

All paths are relative to `CRISP_OUTPUT_ROOT`.

## Training: `checkpoints/<config>/seed_<s>/`
| File | Content |
|---|---|
| `run.provenance.json` | code revision, resolved config, manifests + SHA-256, teacher checkpoints + SHA-256, seed, hardware |
| `train_log.jsonl` | one JSON object per line: `{"epoch", "split": "train"|"val", "phase", "epoch_seconds", <losses>, "mask/excluded_weight_fraction", "mask/excluded_support_fraction", "mask/excluded_pixel_fraction", "solver/*", "solver/gap/rho_weighted_abs", "solver/gap/boundary_abs"}` (gap = |alpha_hat - alpha*|, logged for every projector arm incl. E04); train lines also carry `lr, grad_norm, amp_scale, gpu_peak_gb`; val lines carry the evaluator metrics |
| `selection.json` | `{"selected_epoch", "rule", "val_boundary_f1", "val_bece", "val_dice", "selection_min_epoch"}`; only epochs >= `selection_min_epoch` (36 for every arm, 1 for T01/T02) are eligible |
| `best.pt` | weights of the selected epoch (model, projector, metadata); superseded `selection_epoch_<e>.pt` candidates are deleted during training |
| `final.pt` | weights of the last epoch |
| `last.pt` | only while a run is unfinished: full state incl. optimizer, scheduler, scaler; replaced atomically after every epoch |
| `resume_log.jsonl` | one line per resume (epoch, time, revision) |
| `run_complete.json` | written after the last epoch: `{"epochs", "selected_epoch", "selection_min_epoch", "nonfinite_steps"}`; the Slurm wrappers treat a run as finished only if it exists |

## Evaluation: `metrics/<config>/seed_<s>/<Dataset>/`
| File | Content |
|---|---|
| `projector_on.json`, `projector_off.json` | dataset metrics: `dice, iou, boundary_f1, hd95, hd95_undefined, ece, bece, ba_ece, off_bece, tace, nll, brier, boundary_nll, boundary_brier` (+ display aliases) |
| `<mode>.per_image.csv` | `image_id, dice, iou, boundary_f1, hd95, hd95_undefined` |
| `<mode>.probs.npz` (E00 and E06 only) | `logits` float16 [N,1,H,W] (logit of the evaluated probability; p = sigmoid), `masks` uint8 [N,1,H,W], `image_ids` |
| `*.provenance.json` | membership manifest and digest of the evaluated set |

## Derived: `metrics/<config>/seed_<s>/`
| File | Producer | Content |
|---|---|---|
| `regimes.<mode>.<seen|unseen>.json` | `tools/v2/regime_metrics.py` | per regime (`boundary, near, interior, off_boundary`): `ece, nll, brier, n_pixels`; `robustness`: `bece_q{10,20,30}_b{10,15,20}`; `_inputs` |
| `<Dataset>_posthoc_<method>.json` | `crisp.scripts.posthoc_calibrate` (C03/C04, under `metrics/v2_C0x_<host>/`) | calibration metrics after the source-fitted calibrator |
| `posthoc_projector.pt` | idem (C04) | fitted head, 5-fold CV curve, selected number of epochs |

## Collected: `results_long.csv` (`tools/v2/collect_results.py`)
Columns `experiment, host, seed, dataset, mode, metric, value, source_file, source_sha256`.
`dataset` in {kvasir, clinicdb, cvc300, colondb, etis, seen, unseen, train, val};
`mode` in {projector_on, projector_off, posthoc}. Short metric names:
`dice iou bf1 hd95 hd95u ece bece nll brier bnll bbrier offbece`, regime metrics
`reg<regime><score>`, robustness `beceq<q>b<bins>`, training `maskw masks maskp satlo sathi bisect epochsec`,
amortization gap `gaprho gapwb`, selection (`dataset=val`) `bf1 bece dice epoch`.

## Manuscript keys: `results_values.tex` (`tools/v2/make_tables.py`)
`\resdef{<id>.<host>.<dataset>.<metric>}{mean}` with `.sd` and `.n`;
`<id>off` for projector-off; `pair.<A>-<B>.<host>.<dataset>.<metric>.{mean,lo,hi,dz,n}`;
`cost.<host>.{latency,trainx}`. Run ids `v2_<ID>_<host>[_<suffix>]` map to
`<ID>[-<suffix>]` (e.g. `v2_SZETA_pranet_0p05` -> `SZETA-0p05`).
