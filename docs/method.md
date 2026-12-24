# Method

This document maps the CRISP method objects to implementation modules.

## Core Objects

- Student logits: `z(u)` -> `SegmentationOutput.logits`
- Decoder features: `F_theta(x)` -> `SegmentationOutput.features`
- Boundary weight: `w_b(u)` -> `crisp.modules.boundary.compute_boundary_weight`
- Teacher posterior: `p_T(u)` -> `crisp.modules.teacher_posterior.aggregate_teacher_posterior`
- Boundary posterior target: `t*(u)` -> `crisp.modules.posterior_target.compute_boundary_posterior_target`
- Detached local optimum: `alpha*(u)` -> `crisp.modules.solver.solve_alpha_star`
- Amortized projector: `alpha_hat(u)` -> `crisp.models.projector_head.CRISPProjectorHead`
- Calibrated probability: `p_tilde(u)` -> `crisp.modules.calibration.calibrate_logits_with_alpha`

## Training Loss Decomposition

- Task fitting (cross-entropy in logit space on `alpha_hat * z`)
- Identity regularization `mu (1 - w_b) (alpha_hat - 1)^2`
- Dice regularization
- Amortization consistency

Gradient routing (`method.projector_grad_source`): `task+amort` is full CRISP
(E06); `task` is E04 (`beta = 0`); `amort` is E05, where BCE and Dice see a detached
`alpha_hat`, so the projector learns its data fit from the regression only, while the
identity term still anchors it where `w_b = 0`.

## Numerical Invariants

- `alpha_star` is solved only on detached stabilized logits `z_tilde`.
- The forward path always uses raw student logits `z`.
- `alpha_hat` is explicitly bounded in `[alpha_min, alpha_max]`.
- Teacher probabilities and barycenters are detached.

## Evaluation

- Segmentation geometry metrics
- Boundary-local calibration metrics on per-image top-k `w_b` support, aggregated globally across the dataset
