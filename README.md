# CRISP

[![CI](https://github.com/Khue-0408/CRISP/actions/workflows/ci.yml/badge.svg)](https://github.com/Khue-0408/CRISP/actions/workflows/ci.yml)

**CRISP: Amortized Boundary Posterior Projection for Calibrated Dense Prediction under Cross-Dataset Shift**

CRISP is the official research repository for constrained boundary-posterior
projection in binary polyp segmentation. It combines boundary-local teacher
supervision with a bounded, per-pixel inverse-temperature projection, then
amortizes that projection with a lightweight head for single-pass deployment.

> **Status (v2).** This revision replaces the v1 code and protocol. The full
> experiment matrix is being rerun; **no v2 result is reported yet**. The v1 tables and
> qualitative figures were removed because their raw artifacts cannot be linked to
> exact runs. The v1 code remains available in the git history.

## Overview

The repository provides CRISP for U-Net, U-Net++ and PraNet students; source-only
teacher training; strict source and evaluation membership; segmentation and
calibration metrics; checkpoint selection on source validation; exact resume of
interrupted runs; and byte-linked provenance from configuration to table cell.

Datasets, pretrained weights, trained checkpoints and raw metrics are not committed.

**To reproduce the experiments, follow the runbook: [experiments/README.md](experiments/README.md).**

## Method

During training, CRISP follows this path:

```text
source image
  -> student raw foreground logit z and backbone-specific dense feature tap F_b
  -> frozen teacher consensus p_T
  -> boundary-posterior target t*
  -> detached constrained optimum alpha*
  -> amortized projector alpha_hat(F, z)
  -> task loss + amortization loss
```

At deployment, the teachers and numerical solver are absent:

```text
image
  -> host-specific dense feature tap F_b and original full-resolution raw logit z
  -> bounded projector alpha_hat
  -> sigmoid(alpha_hat * z)
```

Because `alpha_hat` is positive and bounded, multiplying a fixed logit field by
it preserves the hard decision at probability threshold 0.5. Any geometry change
therefore comes from training-time learning, not from threshold changes during
deployment. See [the method notes](docs/method.md) for the implementation map.

![CRISP training and deployment overview](docs/ch3_arc.png)

*CRISP overview. The teacher icons denote a generic M-teacher pool; the default is M=2,
UACANet-L and Polyp-PVT, both retrained on the source-training split only.
Teachers, boundary weighting, and the local solver are training-only, while
deployment retains the student and amortized projector.*

## What changed from v1

* Teachers are retrained from ImageNet weights on the 1305 source-training images
  (T01, T02). The public checkpoints, trained on data that include our validation
  images, are used in one reference arm only (E10).
* CVC-ClinicDB is split by video sequence between training and validation.
* The cross-entropy is computed in logit space and the local solver in float32, which
  fixes vanishing gradients under mixed precision; PraNet starts from ImageNet weights.
* New arms separate the effect of the target, of the scaling and of the explicit
  projection; new controls cover post-hoc projection, teacher corruption and
  annotation noise. Hypotheses and refutation clauses are fixed before the runs
  ([experiments/HYPOTHESES.md](experiments/HYPOTHESES.md)).

The full list of defects found and fixed is in [docs/CODE_AUDIT_v2.md](docs/CODE_AUDIT_v2.md).

## Installation

```bash
python3 -m venv ~/venvs/crisp && source ~/venvs/crisp/bin/activate    # Python 3.10-3.13
pip install -r requirements.txt && pip install -e .
```

`requirements.txt` pins PyTorch 2.7.1, whose default wheels still contain kernels for
Pascal GPUs (P100). `environment.yml` gives the same through conda.

## Data and membership manifests

The current protocol uses the canonical scientific dataset identities
`Kvasir-SEG`, `CVC-ClinicDB`, `CVC-300`, `CVC-ColonDB`, and `ETIS`. The storage
folder aliases `Kvasir` and `ETIS-LaribPolypDB` are accepted and canonicalized;
they are not the manuscript dataset names.

Obtain each dataset from its originating project and follow its access terms:

- [Kvasir-SEG - Simula Open Datasets](https://datasets.simula.no/kvasir-seg/)
- [CVC-ClinicDB - CVC/Grand Challenge](https://polyp.grand-challenge.org/CVCClinicDB/)
- [CVC-ColonDB - CVC database index](https://pages.cvc.uab.es/CVC-Colon/index.php/databases/)
- [CVC-300 / EndoSceneStill - CVC](https://pages.cvc.uab.es/CVC-Colon/index.php/databases/cvc-endoscenestill/)
- [ETIS-LaribPolypDB - Grand Challenge](https://polyp.grand-challenge.org/EtisLarib/)

The CVC pages may require registration or acceptance of the dataset terms. This
repository does not redistribute dataset files.

Splits are explicit manifests, never derived at run time from a seed or a directory
order. `tools/data/prepare_polyp_data.py` creates them once from the PraNet partition,
checks counts (810 + 495 training, 90 + 55 validation, 100/62/60/380/196 test images),
disjointness, duplicates and video separation, and records their digests. Details:
[experiments/DATASETS_AND_CHECKPOINTS.md](experiments/DATASETS_AND_CHECKPOINTS.md).

## Pretrained weights

`tools/assets/registry.yaml` lists every external file with its source and digest
policy, and `tools/assets/fetch_assets.py` downloads and verifies them:
Res2Net-50 v1b and PVTv2-b2 ImageNet weights (all arms), and the public
[UACANet-L](https://github.com/plemeri/UACANet) and
[Polyp-PVT](https://github.com/DengPingFan/Polyp-PVT) checkpoints (E10 only).
Upstream links may change; consult those projects for terms.

## Training and evaluation

On a Slurm cluster:

```bash
cp experiments/slurm/cluster.env.example experiments/slurm/cluster.env   # fill in
bash experiments/setup_server.sh
python experiments/slurm/submit_matrix.py --tier 0 --submit
```

One run without Slurm (after the same setup, with the variables of `cluster.env` and
`assets.env` exported):

```bash
python -m crisp.scripts.train --config-path ../../../configs \
  --config-name experiment/v2/v2_E07_pranet seed=2026 \
  output_dir=$CRISP_OUTPUT_ROOT/checkpoints/v2_E07_pranet/seed_2026 ++resume=auto
python -m crisp.scripts.evaluate --config-path ../../../configs \
  --config-name experiment/v2/v2_E07_pranet seed=2026 \
  ++checkpoint=$CRISP_OUTPUT_ROOT/checkpoints/v2_E07_pranet/seed_2026/best.pt \
  eval_output_dir=$CRISP_OUTPUT_ROOT/metrics/v2_E07_pranet/seed_2026
```

`experiments/matrix.yaml` lists every arm; `configs/experiment/v2/` holds the generated
configs. Checkpoints are selected on source validation from epoch 36 on: maximize B-F1;
among epochs within 0.002 of the maximum choose lower bECE, then higher mDice, then the
earliest epoch. Evaluation of a CRISP arm reports the projector on and off.

## Implemented controls

- **Matched `beta=0`:** uses the same student, teachers, target, projector,
  solver, task objective, schedule, and diagnostics as full CRISP; only the
  amortization coefficient is zero. This is arm E04.
- **Margin Label Smoothing:** adds the binary margin penalty with `m=10` and
  weight `0.1` to the host baseline objective. It is implemented for U-Net and
  PraNet and applies to PraNet's final logit while preserving native side
  supervision.
- **Boundary Weighted Logit Consistency (BWCR):** uses two independently
  transformed source views, inverse-aligns their final raw logits, and applies
  the native linear distance weighting with `lambda_min=0.01`, `lambda_max=1`,
  and radius `10`. It is implemented for U-Net and PraNet, uses no target-domain
  labels or target statistics, and introduces no target-time consistency
  machinery; target inference remains one ordinary student forward pass.
- **Global Temperature Scaling:** fits a positive scalar on frozen source
  validation logits in `crisp.scripts.posthoc_calibrate`. The mechanism is
  available, but no real fitted result artifact is bundled.
- **Post-hoc projector (C04):** CRISP's projector head, initialized at the identity and
  fitted with hard labels on source validation on top of the frozen baseline. The number
  of epochs comes from a 5-fold cross-validation that keeps videos together, followed by
  a refit on all validation images.

## Metrics

The primary reported metrics are:

- `mDice` and `mIoU` for region overlap;
- `B-F1` for boundary agreement;
- `HD95` for boundary distance; and
- `bECE` for boundary-support calibration.

The evaluator also exposes `off-bECE`, `ECE`, `BA-ECE`, `TACE`, global Brier and
NLL, and canonical-support boundary Brier and boundary NLL. The bECE support is
selected per image and pooled across the dataset; boundary Brier/NLL retain the
fixed canonical 20% support independently of bECE sensitivity settings.

## Reproducibility and provenance

Current runs bind scientific identity to the resolved config SHA-256, Git SHA,
source manifest hashes, student initialization bytes, and teacher checkpoint
bytes. Checkpoints link to the exact run ID and selection record. Evaluations
bind the checkpoint byte SHA-256, evaluation config, mode, dataset identity, and
exact evaluation-membership SHA-256. Export rows preserve those links and reject
path-versus-provenance conflicts.

Tables are generated from collected artifacts only; a missing run leaves its cells empty.

## Repository structure

```text
configs/              Hydra configs; experiment/v2/ holds the current matrix
experiments/          Runbook, matrix, hypotheses, split manifests, Slurm jobs
tools/                Asset download, data preparation, monitoring, statistics, tables
scripts/              Training, evaluation, verification, and export entry points
src/crisp/            CRISP package source
src/crisp/data/       Dataset membership and image-mask loading
src/crisp/engine/     Training, checkpoint selection, and evaluation
src/crisp/metrics/    Segmentation and calibration metrics
src/crisp/models/     Student, teacher, adapter, and projector modules
src/crisp/modules/    Boundary, posterior, solver, calibration, and control losses
tests/                Scientific invariant and integration tests
docs/                 Method, dataset notes and code audit
1_baseline/           Retained upstream source required for model compatibility
```

## Citation

Please cite the current manuscript:

```bibtex
@unpublished{vo_crisp,
  author = {Ngoc-Khue Nguyen Vo and Thanh-Trung Huynh and Huy-Hieu Pham and Viet-Sang Dinh},
  title = {CRISP: Amortized Boundary Posterior Projection for Calibrated Dense Prediction under Cross-Dataset Shift},
  note = {Manuscript},
  url = {https://github.com/Khue-0408/CRISP}
}
```

A DOI and publication year are intentionally omitted until authoritative
publication metadata is available. Machine-readable repository metadata is in
[CITATION.cff](CITATION.cff).

## License and third-party code

CRISP-authored code is released under the [MIT License](LICENSE). The
`1_baseline/` tree contains retained upstream implementations needed for model
and checkpoint compatibility. Upstream license or notice files are preserved
where they are included (notably UACANet and U-Net++); other retained components
remain subject to their upstream terms. Review those upstream repositories and
terms before redistribution or commercial use. See the
[third-party notices](THIRD_PARTY_NOTICES.md) for component-specific details.
