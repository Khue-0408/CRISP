"""CRISP v2 foundation tests: mathematical identities and new controls.

These tests verify *mathematical* statements made in the revised manuscript
and the behaviour of the new experimental controls. They do not and cannot
verify any empirical claim.
"""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from crisp.engine.trainer import Trainer
from crisp.models.base import SegmentationOutput
from crisp.models.projector_head import CRISPProjectorHead
from crisp.modules.calibration import calibrate_logits_with_alpha
from crisp.modules.geometry_posterior import geometry_posterior
from crisp.modules.losses import masking_diagnostics
from crisp.modules.solver import projection_gradient, solve_alpha_star
from crisp.modules.posthoc_projector import (
    PosthocProjectorConfig, apply_posthoc_projector, build_identity_head, fit_posthoc_projector, grouped_folds,
)
from crisp.modules.teacher_posterior import (
    aggregate_teacher_posterior,
    agreement_term_is_informative,
)
from crisp.tests_support.toy_data import make_toy_batch

LAM, MU, AMIN, AMAX, EPS, ZETA, ZMAX = 1.0, 0.25, 0.5, 1.75, 1e-3, 0.1, 8.0


def _pixel_task_term(alpha, z, t, w):
    """Per-pixel bracket of L_task (BCE + identity), without Dice."""
    p = torch.sigmoid(alpha * z)
    bce = -(t * torch.log(p) + (1 - t) * torch.log(1 - p))
    return (1 + LAM * w) * bce + MU * (1 - w) * (alpha - 1) ** 2


# --------------------------------------------------------------- gradients
def test_task_loss_gradient_in_alpha_equals_projection_gradient():
    """d/d alpha of the task-loss bracket is exactly g(alpha; z, t, w).

    Consequence: beta = 0 does not remove
    optimization toward the projection optimum; it removes explicit regression.
    """
    torch.manual_seed(0)
    z = torch.empty(4096).uniform_(-ZMAX, ZMAX)
    z = torch.where(z.abs() < ZETA, torch.full_like(z, 0.5), z)  # floor inactive
    t = torch.rand(4096).clamp(EPS, 1 - EPS)
    w = torch.rand(4096)
    alpha = torch.empty(4096).uniform_(AMIN, AMAX).requires_grad_(True)
    grad = torch.autograd.grad(_pixel_task_term(alpha, z, t, w).sum(), alpha)[0]
    g = projection_gradient(alpha.detach(), z, t, w, LAM, MU)
    torch.testing.assert_close(grad, g, rtol=1e-5, atol=1e-6)


def test_task_loss_stationary_point_coincides_with_detached_optimum():
    """At fixed z with |z| in [zeta, Zmax] the per-pixel task term and the
    stabilized projection objective share their constrained minimiser."""
    torch.manual_seed(1)
    z = torch.tensor([[[[0.7, -2.0, 3.5, 0.15]]]])
    t = torch.tensor([[[[0.83, 0.10, 0.55, 0.9]]]])
    w = torch.tensor([[[[0.9, 0.6, 0.2, 1.0]]]])
    star, _ = solve_alpha_star(z, t, w, LAM, MU, AMIN, AMAX, zmax=ZMAX, zeta=ZETA,
                               newton_steps=20, bisection_steps=60)
    alpha = torch.full_like(z, 1.0, requires_grad=True)
    opt = torch.optim.LBFGS([alpha], max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        a = alpha.clamp(AMIN, AMAX)
        loss = _pixel_task_term(a, z, t, w).sum()
        loss.backward()
        return loss

    for _ in range(5):
        opt.step(closure)
    torch.testing.assert_close(alpha.detach().clamp(AMIN, AMAX), star, rtol=0, atol=2e-3)


def test_amortization_gradient_is_curvature_preconditioned_task_gradient():
    """Near the optimum, d/d alpha (alpha - a*)^2 / 2 ~= g(alpha) / g'(a*).

    The explicit regression is a Newton-preconditioned version of the implicit
    task-loss signal: same fixed point, different per-pixel scaling.
    """
    z, t, w = (torch.tensor([1.3], dtype=torch.float64), torch.tensor([0.8], dtype=torch.float64),
               torch.tensor([0.7], dtype=torch.float64))
    lo, hi = torch.tensor([AMIN], dtype=torch.float64), torch.tensor([AMAX], dtype=torch.float64)
    for _ in range(200):                      # exact interior root by bisection
        mid = 0.5 * (lo + hi)
        gm = projection_gradient(mid, z, t, w, LAM, MU)
        lo, hi = torch.where(gm < 0, mid, lo), torch.where(gm < 0, hi, mid)
    a_star = 0.5 * (lo + hi)
    assert AMIN < a_star.item() < AMAX
    h = 1e-4
    a = a_star + h
    g = projection_gradient(a, z, t, w, LAM, MU)
    s = torch.sigmoid(a_star * z)
    g_prime = (1 + LAM * w) * s * (1 - s) * z ** 2 + 2 * MU * (1 - w)
    torch.testing.assert_close(g / g_prime, a - a_star, rtol=5e-3, atol=1e-6)


# ------------------------------------------------------- teacher aggregation
def test_agreement_penalty_cancels_for_two_teachers():
    torch.manual_seed(2)
    p = [torch.rand(2, 1, 8, 8), torch.rand(2, 1, 8, 8)]
    with_agree, w1 = aggregate_teacher_posterior(p, tau=1.0, gamma=1.5, mode="weighted")
    entropy_only, w2 = aggregate_teacher_posterior(p, tau=1.0, gamma=0.0, mode="weighted")
    entropy_mode, _ = aggregate_teacher_posterior(p, tau=1.0, gamma=1.5, mode="entropy")
    torch.testing.assert_close(with_agree, entropy_only)
    torch.testing.assert_close(with_agree, entropy_mode)
    assert not agreement_term_is_informative(2)


def test_agreement_penalty_is_informative_for_three_teachers():
    torch.manual_seed(3)
    p = [torch.rand(1, 1, 8, 8) for _ in range(3)]
    a, _ = aggregate_teacher_posterior(p, tau=1.0, gamma=1.5, mode="weighted")
    b, _ = aggregate_teacher_posterior(p, tau=1.0, gamma=0.0, mode="weighted")
    assert (a - b).abs().max() > 1e-4
    assert agreement_term_is_informative(3)


def test_symmetric_two_teacher_disagreement_degenerates_to_equal_average():
    p1 = torch.full((1, 1, 2, 2), 0.9)
    p2 = 1.0 - p1
    pT, w = aggregate_teacher_posterior([p1, p2], tau=1.0, gamma=1.5)
    torch.testing.assert_close(w, torch.full_like(w, 0.5))
    torch.testing.assert_close(pT, torch.full_like(pT, 0.5))


def test_entropy_weighting_prefers_confident_teacher_even_if_wrong():
    """Low entropy is not correctness: a confidently wrong teacher dominates."""
    wrong_confident = torch.full((1, 1, 1, 1), 0.02)   # truth is foreground
    right_hesitant = torch.full((1, 1, 1, 1), 0.65)
    pT, w = aggregate_teacher_posterior([wrong_confident, right_hesitant], tau=1.0, gamma=1.5)
    assert w[0].item() > w[1].item()
    assert pT.item() < 0.5 * (0.02 + 0.65)


# ------------------------------------------------------------- near-zero z
def test_reachable_family_diameter_vanishes_at_both_ends():
    """D(z) = sigma(amax z) - sigma(amin z): alpha is weakly identifiable as
    z -> 0 and as |z| -> infinity."""
    z = torch.tensor([0.0, 1e-3, 1.0, 2.0, 30.0])
    d = torch.sigmoid(AMAX * z) - torch.sigmoid(AMIN * z)
    assert d[0].item() == 0.0
    assert d[1].item() < 1e-3
    assert d[2].item() > 0.1
    assert d[4].item() < 1e-6


def test_strong_convexity_modulus_matches_stated_formula_and_is_small():
    """m0 = m_sigma zeta^2 with m_sigma = sigma'(amax Zmax). It is valid but
    numerically tiny for the locked constants, so the global Lipschitz constant
    L_g / m0 is not a practical sensitivity bound."""
    a = AMAX * ZMAX
    m_sigma = torch.sigmoid(torch.tensor(a)) * (1 - torch.sigmoid(torch.tensor(a)))
    m0 = (m_sigma * ZETA ** 2).item()
    assert 1e-10 < m0 < 1e-7


def test_masking_diagnostics_are_fractions_and_count_correctly():
    logits = torch.tensor([[[[0.05, 2.0], [-0.02, -3.0]]]])
    wb = torch.tensor([[[[1.0, 1.0], [0.5, 0.0]]]])
    d = masking_diagnostics(logits, wb, zeta=0.1, zmax=8.0, support_fraction=0.5)
    torch.testing.assert_close(d["mask/excluded_weight_fraction"], torch.tensor(1.5 / 2.5))
    torch.testing.assert_close(d["mask/excluded_pixel_fraction"], torch.tensor(0.5))
    for value in d.values():
        assert 0.0 <= value.item() <= 1.0


# --------------------------------------------------- threshold invariance
def test_positive_scaling_never_flips_the_half_threshold_mask():
    torch.manual_seed(4)
    z = torch.randn(10000) * 5
    z[:10] = 0.0
    alpha = torch.empty(10000).uniform_(1e-3, 50.0)
    assert torch.equal(torch.sigmoid(alpha * z) >= 0.5, z >= 0)


def test_positive_scaling_can_flip_masks_at_other_thresholds():
    z, alpha = torch.tensor([0.5]), torch.tensor([3.0])
    tau = 0.7
    assert (torch.sigmoid(z) >= tau).item() != (torch.sigmoid(alpha * z) >= tau).item()


# ----------------------------------------------------- teacher-free target
def test_geometry_posterior_properties():
    mask = torch.zeros(1, 1, 32, 32)
    mask[..., 8:24, 8:24] = 1
    p = geometry_posterior(mask, tau_g=2.0)
    assert p.min() >= 0 and p.max() <= 1
    assert p[0, 0, 16, 16] > 0.95 and p[0, 0, 0, 0] < 0.05
    assert abs(p[0, 0, 16, 8].item() - 0.5) < 0.3   # near the contour
    assert not p.requires_grad


# ------------------------------------------------------ complexity formula
@pytest.mark.parametrize("channels,expected", [(32, 56193), (128, 111489), (256, 185217)])
def test_projector_parameter_count_formula(channels, expected):
    head = CRISPProjectorHead(channels)
    analytic = 9 * 64 * (channels + 1) + 2 * 64 + 9 * 64 * 64 + 2 * 64 + 64 + 1
    assert analytic == expected
    assert sum(p.numel() for p in head.parameters()) == expected


# ------------------------------------------- C04: post-hoc projector head
def _posthoc_data(n=20, seed=5):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(n, 1, 32, 32, generator=g) * 6           # over-confident by a factor 2
    masks = (torch.rand(n, 1, 32, 32, generator=g) < torch.sigmoid(logits / 2)).float()
    return torch.randn(n, 4, 8, 8, generator=g), logits, masks


def test_posthoc_head_starts_at_the_identity_and_has_the_projector_capacity():
    head = build_identity_head(32, PosthocProjectorConfig())
    alpha = head(torch.randn(2, 32, 11, 11), torch.randn(2, 1, 44, 44) * 5)
    assert torch.allclose(alpha, torch.ones_like(alpha), atol=1e-6)
    assert sum(p.numel() for p in head.parameters()) == 56193     # PraNet row of the complexity table


def test_posthoc_head_reduces_nll_keeps_the_mask_and_refits_for_the_cv_epoch_count():
    features, logits, masks = _posthoc_data()
    cfg = PosthocProjectorConfig(max_epochs=6, batch_size=5, lr=5e-3)
    head, record = fit_posthoc_projector(features, logits, masks, [str(i) for i in range(20)], cfg,
                                         torch.device("cpu"))
    probs = apply_posthoc_projector(head, features, logits)       # no label argument
    before = F.binary_cross_entropy_with_logits(logits, masks)
    assert F.binary_cross_entropy(probs, masks) < before
    assert torch.equal(probs >= 0.5, logits >= 0)
    assert len(record["cv_nll"]) == 7 and 0 < record["selected_epochs"] <= 6
    assert record["cv_nll"][record["selected_epochs"]] == min(record["cv_nll"])
    assert record["cv_nll"][0] == pytest.approx(before.item(), rel=1e-5)   # epoch 0 is the identity


def test_posthoc_folds_never_split_a_video():
    groups = [f"k{i}" for i in range(90)] + ["seqA"] * 25 + ["seqB"] * 20 + ["seqC"] * 10
    folds = grouped_folds(groups, 5, seed=0)
    assert sorted(i for f in folds for i in f) == list(range(145))
    assert max(map(len, folds)) - min(map(len, folds)) <= 1
    for name in ("seqA", "seqB", "seqC"):
        assert sum(any(groups[i] == name for i in f) for f in folds) == 1


# ------------------------------------------------------- trainer controls
class _TinyStudent(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Conv2d(3, 4, 3, padding=1)
        self.final = nn.Conv2d(4, 1, 1)

    def forward(self, images):
        f = torch.tanh(self.encoder(images))
        return SegmentationOutput(logits=self.final(f), features=F.avg_pool2d(f, 4))


class _FixedTeachers(nn.Module):
    def forward(self, images):
        b, _, h, w = images.shape
        return [torch.full((b, 1, h, w), v, device=images.device) for v in (0.2, 0.8)]


def _cfg(grad_source="task+amort", target_mode="boundary_posterior", beta=0.35,
         use_teachers=True, aggregation="entropy"):
    return {
        "training": {"total_epochs": 120, "phases": {"baseline_warmup": 25, "crisp_full": 65,
                     "finetune": 30, "phase2_ramp_epochs": 10}, "mixed_precision": False},
        "method": {"use_crisp": True, "use_projector": True, "use_teachers": use_teachers,
                   "target_mode": target_mode, "use_boundary_weighted_task": True,
                   "use_identity_regularization": True, "use_amortization_loss": True,
                   "projector_grad_source": grad_source},
        "crisp": {"boundary": {"sigma_b": 6.0, "mode": "gaussian_soft_field"},
                  "teacher": {"tau": 1.0, "gamma": 1.5, "strict": use_teachers,
                              "aggregation": aggregation},
                  "geometry_target": {"tau_g": 2.0},
                  "projection": {"lambda": 1.0, "mu": 0.25, "beta": beta, "eta_dice": 0.5,
                                 "alpha_min": 0.5, "alpha_max": 1.75, "eps_target": 1e-3,
                                 "zeta": 0.1, "zmax": 8.0},
                  "solver": {"newton_steps": 3, "bisection_steps": 12}},
    }


def _projector_grads(cfg, teachers=True):
    torch.manual_seed(11)
    model, projector = _TinyStudent(), CRISPProjectorHead(4)
    trainer = Trainer(model, projector, _FixedTeachers() if teachers else None, cfg)
    batch = make_toy_batch(batch_size=2, image_size=32)
    out = trainer.train_one_step(batch, epoch=90, step=0)
    g_proj = torch.autograd.grad(out.loss, projector.conv1.weight, retain_graph=True,
                                 allow_unused=True)[0]
    g_student = torch.autograd.grad(out.loss, model.final.weight, allow_unused=True)[0]
    return out, g_proj, g_student


def test_explicit_only_arm_gets_its_data_fit_from_the_regression_and_keeps_the_prior():
    """E05: with beta = 0 and mu = 0 nothing reaches the projector (BCE and Dice are
    detached); the identity prior alone does, and so does the regression."""
    out, g_proj, g_student = _projector_grads(_cfg(grad_source="amort"))
    assert g_proj is not None and g_proj.abs().sum() > 0
    assert g_student is not None and g_student.abs().sum() > 0
    neither = _cfg(grad_source="amort", beta=0.0)
    neither["crisp"]["projection"]["mu"] = 0.0
    _, g_none, _ = _projector_grads(neither)
    assert g_none is None or g_none.abs().sum() == 0
    _, g_prior, _ = _projector_grads(_cfg(grad_source="amort", beta=0.0))
    assert g_prior.abs().sum() > 0
    assert "mask/excluded_weight_fraction" in out.logs


@pytest.mark.parametrize("grad_source", ["amort", "task", "task+amort"])
def test_every_scaling_arm_anchors_alpha_where_the_boundary_weight_is_zero(grad_source):
    """The gradient on alpha_hat at w_b = 0 is that of mu (alpha_hat - 1)^2 / |Omega|
    in E05, and non-zero in every arm."""
    class Capture(nn.Module):
        def __init__(self):
            super().__init__()
            self.level = nn.Parameter(torch.tensor(1.3))

        def forward(self, features, logits):
            self.alpha = self.level.expand_as(logits).clone()
            self.alpha.retain_grad()
            return self.alpha

    cfg = _cfg(grad_source=grad_source, beta=0.0 if grad_source == "task" else 0.35)
    cfg["crisp"]["boundary"]["sigma_b"] = 0.5       # w_b underflows to 0 a few pixels away
    torch.manual_seed(3)
    projector = Capture()
    trainer = Trainer(_TinyStudent(), projector, _FixedTeachers(), cfg)
    batch = make_toy_batch(batch_size=2, image_size=64)
    trainer.train_one_step(batch, epoch=90, step=0).loss.backward()
    from crisp.modules.boundary import compute_boundary_weight
    zero = compute_boundary_weight(batch["mask"], sigma_b=0.5, mode="gaussian_soft_field") == 0
    assert zero.any()
    grad = projector.alpha.grad[zero]
    assert (grad.abs() > 0).all()
    if grad_source == "amort":
        expected = 2 * 0.25 * (1.3 - 1.0) / batch["mask"].numel()
        assert torch.allclose(grad, torch.full_like(grad, expected), rtol=1e-4)


def test_amort_only_requires_amortization_loss():
    cfg = _cfg(grad_source="amort")
    cfg["method"]["use_amortization_loss"] = False
    with pytest.raises(ValueError):
        Trainer(_TinyStudent(), CRISPProjectorHead(4), _FixedTeachers(), cfg)


@pytest.mark.parametrize("target_mode", ["geometry_posterior", "boundary_hard"])
def test_teacher_free_targets_run_without_teachers(target_mode):
    out, g_proj, g_student = _projector_grads(
        _cfg(target_mode=target_mode, use_teachers=False), teachers=False)
    assert torch.isfinite(out.loss)
    assert g_proj.abs().sum() > 0 and g_student.abs().sum() > 0


# ------------------------------------------------------------ corruptions
from crisp.modules.corruptions import corrupt_annotation, corrupt_teachers  # noqa: E402


def _blob():
    m = torch.zeros(2, 1, 64, 64)
    m[..., 20:44, 20:44] = 1
    return m


def test_teacher_corruption_is_deterministic_and_correlation_controlled():
    p = [_blob() * 0.9, _blob() * 0.8]
    ids = ["Kvasir-SEG/a", "Kvasir-SEG/b"]
    a = corrupt_teachers(p, ids, 2026, "omission", correlated=True, side=16)
    b = corrupt_teachers(p, ids, 2026, "omission", correlated=True, side=16)
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y)
    zero_a = (a[0] == 0) & (p[0] > 0)
    zero_b = (a[1] == 0) & (p[1] > 0)
    assert torch.equal(zero_a, zero_b)            # correlated: same omitted region
    ind = corrupt_teachers(p, ids, 2026, "omission", correlated=False, side=16)
    assert not torch.equal((ind[0] == 0) & (p[0] > 0), (ind[1] == 0) & (p[1] > 0))


def test_teacher_displacement_changes_area_monotonically():
    p = [_blob()]
    out = corrupt_teachers(p, ["x/a", "x/b"], 1, "displacement", correlated=True, radius=3)
    assert not torch.equal(out[0], p[0])
    assert out[0].min() >= 0 and out[0].max() <= 1


def test_joint_annotation_noise_is_binary_deterministic_and_nontrivial():
    m = _blob()
    ids = ["Kvasir-SEG/a", "Kvasir-SEG/b"]
    a = corrupt_annotation(m, ids, 7, max_radius=3, n_flip_boxes=1, flip_side=12)
    b = corrupt_annotation(m, ids, 7, max_radius=3, n_flip_boxes=1, flip_side=12)
    assert torch.equal(a, b)
    assert set(a.unique().tolist()) <= {0.0, 1.0}
    assert not torch.equal(a, m)


def test_omission_boxes_hit_the_foreground_and_flips_hit_the_boundary():
    import torch
    from crisp.modules.corruptions import corrupt_annotation, corrupt_teachers
    p = torch.zeros(1, 1, 128, 128)
    p[..., 50:90, 40:80] = 0.9           # a 40x40 'lesion' far from uniform-box odds
    out = corrupt_teachers([p, p.clone()], ["img"], seed=1, kind="omission", correlated=True,
                           n_boxes=1, side=24)
    assert float((p - out[0]).abs().sum()) > 0          # the box removed foreground
    assert torch.equal(out[0], out[1])                   # correlated: identical for all teachers
    y = torch.zeros(1, 1, 128, 128)
    y[..., 50:90, 40:80] = 1
    yn = corrupt_annotation(y, ["img"], seed=1, max_radius=0, n_flip_boxes=1, flip_side=10)
    changed = (yn != y)
    assert changed.any()
    ys, xs = torch.nonzero(changed[0, 0], as_tuple=True)
    near = ((ys >= 40) & (ys < 100) & (xs >= 30) & (xs < 90))
    assert bool(near.all())                              # the flip box sits on the contour
