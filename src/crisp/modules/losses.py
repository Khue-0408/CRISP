"""
Loss functions for baseline and CRISP training.

CRISP training combines:
- projected task fitting over the calibrated probability p̃(u),
- off-boundary identity regularization on alpha_hat,
- Dice loss on the calibrated output,
- amortization consistency between alpha_hat and detached alpha*.

The scientific definitions are governed by the current CRISP manuscript.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F


PRANET_NATIVE_SIDE_KEYS = ("lateral_map_5", "lateral_map_4", "lateral_map_3")
PRANET_NATIVE_AUX_KEYS = (*PRANET_NATIVE_SIDE_KEYS, "lateral_map_2")


def pranet_native_structure_loss(pred: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """PraNet's effective BCE plus weighted IoU from MyTrain.py."""
    if pred.shape != mask.shape:
        raise ValueError("PraNet prediction and mask must have matching shapes.")
    mask = mask.float()
    weight = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    # MyTrain.py passes legacy reduce='none'. Its nonempty string is treated as
    # True by PyTorch, so the effective BCE is a scalar mean, not pixelwise BCE.
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction="mean")
    wbce = (weight * wbce).sum(dim=(2, 3)) / weight.sum(dim=(2, 3))
    probability = torch.sigmoid(pred)
    intersection = (probability * mask * weight).sum(dim=(2, 3))
    union = ((probability + mask) * weight).sum(dim=(2, 3))
    wiou = 1 - (intersection + 1) / (union - intersection + 1)
    return (wbce + wiou).mean()


def pranet_native_side_losses(
    aux: dict[str, torch.Tensor] | None, mask: torch.Tensor
) -> Dict[str, torch.Tensor]:
    """Sum PraNet's three native side-map losses, excluding final lateral_map_2."""
    if aux is None or set(aux) != set(PRANET_NATIVE_AUX_KEYS):
        raise ValueError(f"PraNet auxiliary maps must be exactly {PRANET_NATIVE_AUX_KEYS}.")
    side_losses = {
        f"native_aux/{key}": pranet_native_structure_loss(aux[key], mask)
        for key in PRANET_NATIVE_SIDE_KEYS
    }
    return {"native_aux_loss": sum(side_losses.values()), **side_losses}


def dice_loss(
    probs: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1.0,
) -> torch.Tensor:
    """
    Compute soft Dice loss between predicted probabilities and a binary mask.

    Parameters
    ----------
    probs:
        Predicted probabilities [B, 1, H, W].
    target:
        Binary ground-truth mask [B, 1, H, W].
    eps:
        Smoothing constant for numerical stability.

    Returns
    -------
    torch.Tensor
        Scalar Dice loss.

    CRISP reference
    ---------------
    Current CRISP task-loss contract:
      L_Dice(p̃, y) = 1 - (2 Σ_u p̃(u) y(u) + ε_d) / (Σ_u p̃(u) + Σ_u y(u) + ε_d)
    """
    # Flatten spatial dimensions for numerically stable summation.
    p_flat = probs.reshape(probs.shape[0], -1)       # [B, N]
    t_flat = target.reshape(target.shape[0], -1)      # [B, N]

    intersection = (p_flat * t_flat).sum(dim=1)       # [B]
    cardinality = p_flat.sum(dim=1) + t_flat.sum(dim=1)  # [B]

    dice = (2.0 * intersection + eps) / (cardinality + eps)  # [B]
    return (1.0 - dice).mean()  # scalar


def baseline_bce_dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    dice_weight: float = 0.5,
) -> Dict[str, torch.Tensor]:
    """
    Compute the standard BCE + Dice loss used for baseline segmentation training.

    This function exists so CRISP and non-CRISP baselines can share a common
    training engine with only method-specific branches where necessary.

    Parameters
    ----------
    logits:
        Raw foreground logits [B, 1, H, W].
    target:
        Binary ground-truth mask [B, 1, H, W].
    dice_weight:
        Weight applied to the Dice loss term.

    Returns
    -------
    Dict[str, torch.Tensor]
        ``{'loss': ..., 'bce': ..., 'dice': ...}``
    """
    bce = F.binary_cross_entropy_with_logits(logits, target.float(), reduction="mean")
    probs = torch.sigmoid(logits)
    dl = dice_loss(probs, target.float())
    total = bce + dice_weight * dl
    return {"loss": total, "bce": bce, "dice": dl}


def crisp_task_loss(
    calibrated_probs: torch.Tensor,
    clipped_target: torch.Tensor,
    boundary_weight: torch.Tensor,
    alpha_hat: torch.Tensor,
    mask: torch.Tensor,
    lambda_value: float,
    mu_value: float,
    eta_dice: float,
    apply_boundary_weight: bool = True,
    apply_identity_regularization: bool = True,
    scaled_logits: torch.Tensor | None = None,
) -> Dict[str, torch.Tensor]:
    """
    Compute the CRISP projected task-fitting loss.

    When ``scaled_logits`` (= α̂·z) is given, the cross-entropy is evaluated in
    float32 in logit space, BCE(σ(s), t) = softplus(s) - t·s, which is exact,
    has the Appendix-B gradient α̂(p̃ - t) at every pixel and cannot overflow
    under mixed precision. The probability-clamp path is kept only for callers
    that pass probabilities alone.

    Parameters
    ----------
    calibrated_probs:
        Calibrated probability map p̃(u) = σ(α̂ · z) [B,1,H,W].
    clipped_target:
        Clipped boundary posterior target t*_ε(u) [B,1,H,W].
    boundary_weight:
        Boundary weighting field w_b(u) [B,1,H,W].
    alpha_hat:
        Predicted inverse-temperature field α̂(u) [B,1,H,W].
    mask:
        Binary ground-truth mask y(u) [B,1,H,W].
    lambda_value:
        Boundary projection coefficient λ.
    mu_value:
        Identity regularization coefficient μ.
    eta_dice:
        Weight of the Dice term η.

    Returns
    -------
    Dict[str, torch.Tensor]
        Dictionary containing total task loss and individual components.

    CRISP reference
    ---------------
    Current CRISP amortization-loss contract:
      L_task = mean_u [ (1 + λ w_b(u)) BCE(p̃(u), t_eps(u))
                        + μ (1-w_b(u))(α̂(u)-1)² ]
              + η L_Dice(p̃, y)

    Notes
    -----
    The default behavior implements the current CRISP loss contract. Optional flags
    are used only by config-driven ablations so the main CRISP objective remains
    unchanged.
    """
    if calibrated_probs.shape != clipped_target.shape:
        raise ValueError("calibrated_probs and clipped_target must have matching shapes.")
    if alpha_hat.shape != boundary_weight.shape:
        raise ValueError("alpha_hat and boundary_weight must have matching shapes.")

    # --- Weighted BCE ---
    # Element-wise BCE: -t log(p̃) - (1-t) log(1-p̃)
    clipped_target = clipped_target.float()
    boundary_weight = boundary_weight.float()
    alpha_hat = alpha_hat.float()
    calibrated_probs = calibrated_probs.float()
    if scaled_logits is not None:
        if scaled_logits.shape != clipped_target.shape:
            raise ValueError("scaled_logits and clipped_target must have matching shapes.")
        s = scaled_logits.float()
        bce_pixelwise = F.softplus(s) - clipped_target * s
    else:
        eps_bce = 1e-7
        p_clamped = calibrated_probs.clamp(eps_bce, 1.0 - eps_bce)
        bce_pixelwise = -(
            clipped_target * p_clamped.log()
            + (1.0 - clipped_target) * (1.0 - p_clamped).log()
        )
    # Boundary weighting on BCE.
    bce_weight = (
        1.0 + lambda_value * boundary_weight
        if apply_boundary_weight
        else torch.ones_like(boundary_weight)
    )
    weighted_bce = bce_weight * bce_pixelwise

    # --- Identity regularization ---
    # μ(1 - w_b)(α̂ - 1)² penalizes deviation from identity away from boundary.
    if apply_identity_regularization:
        identity_reg = mu_value * (1.0 - boundary_weight) * (alpha_hat - 1.0).pow(2)
    else:
        identity_reg = torch.zeros_like(weighted_bce)

    # --- Per-pixel combined, then mean ---
    pixel_loss = weighted_bce + identity_reg
    bce_dice_part = pixel_loss.mean()

    # --- Dice loss on calibrated probs vs hard mask ---
    dl = dice_loss(calibrated_probs, mask.float())

    # --- Total task loss ---
    total = bce_dice_part + eta_dice * dl

    return {
        "task_loss": total,
        "weighted_bce": weighted_bce.mean(),
        "identity_reg": identity_reg.mean(),
        "dice": dl,
    }


def crisp_amortization_loss(
    alpha_hat: torch.Tensor,
    alpha_star: torch.Tensor,
    boundary_weight: torch.Tensor,
    logits: torch.Tensor,
    zeta: float,
    zmax: float = 8.0,
) -> Dict[str, torch.Tensor]:
    """
    Compute the CRISP amortization consistency loss.

    Parameters
    ----------
    alpha_hat:
        Predicted inverse-temperature field [B,1,H,W] (keeps gradients).
    alpha_star:
        Detached local optimum field from the solver [B,1,H,W].
    boundary_weight:
        Boundary weighting field w_b [B,1,H,W].
    logits:
        Raw student logits z(u) [B,1,H,W] — used for confidence mask.
    zeta:
        Logit magnitude threshold defining the confidence mask.

    Returns
    -------
    Dict[str, torch.Tensor]
        Dictionary containing amortization loss and auxiliary diagnostics.

    CRISP reference
    ---------------
    Manuscript, Eqs. (Lamort) and (rho):
      L_amort = mean_u [ ρ(u) (α̂(u) - sg[α*(u)])² ]
      ρ(u) = w_b(u) · 1{|z_clip(u)| ≥ ζ}
    """
    if alpha_hat.shape != alpha_star.shape:
        raise ValueError("alpha_hat and alpha_star must have matching shapes.")
    if alpha_star.requires_grad:
        raise ValueError("alpha_star must be detached before amortization supervision.")

    if zmax <= 0:
        raise ValueError(f"zmax must be positive, got {zmax}.")
    if zeta <= 0:
        raise ValueError(f"zeta must be positive, got {zeta}.")

    # Solver stabilization floors |z_tilde| to zeta; identifiability support
    # must instead use the detached logit after clipping, before that floor.
    z_clip = logits.detach().clamp(-zmax, zmax)
    confident = (z_clip.abs() >= zeta).to(boundary_weight.dtype)  # [B,1,H,W]
    rho = boundary_weight * confident  # [B,1,H,W]

    # Amortization MSE with stop-gradient on alpha_star.
    diff_sq = (alpha_hat - alpha_star.detach()).pow(2)

    # Paper objective: mean_u [rho(u) * (alpha_hat - sg[alpha_star])^2].
    amort_loss = (rho * diff_sq).mean()

    return {
        "amort_loss": amort_loss,
        "rho_coverage": rho.mean(),
        "confident_coverage": confident.mean(),
        "alpha_hat_mean": alpha_hat.mean().detach(),
        "alpha_star_mean": alpha_star.mean().detach(),
    }


def crisp_total_loss(
    task_loss_dict: Dict[str, torch.Tensor],
    amort_loss_dict: Dict[str, torch.Tensor],
    beta_value: float,
) -> Dict[str, torch.Tensor]:
    """
    Combine task and amortization losses into the final CRISP objective.

    Parameters
    ----------
    task_loss_dict:
        Dictionary produced by ``crisp_task_loss``.
    amort_loss_dict:
        Dictionary produced by ``crisp_amortization_loss``.
    beta_value:
        Weight applied to the amortization term (current default 0.35).

    Returns
    -------
    Dict[str, torch.Tensor]
        Dictionary containing the total CRISP loss and all named sub-losses.

    CRISP reference
    ---------------
    Current CRISP contract: L_CRISP = L_task + β L_amort.
    """
    total = task_loss_dict["task_loss"] + beta_value * amort_loss_dict["amort_loss"]

    combined: Dict[str, torch.Tensor] = {"loss": total}
    combined.update(task_loss_dict)
    combined.update(amort_loss_dict)
    return combined


def masking_diagnostics(
    logits: torch.Tensor,
    boundary_weight: torch.Tensor,
    zeta: float,
    zmax: float = 8.0,
    support_fraction: float = 0.2,
) -> Dict[str, torch.Tensor]:
    """Quantify which boundary pixels the amortization mask rho excludes.

    Pixels with |z_clip| < zeta receive no *explicit*
    amortization supervision (they still receive task-loss gradients). This
    reports, without changing training:

    * ``excluded_weight_fraction``: sum w_b (1 - 1{|z|>=zeta}) / sum w_b;
    * ``excluded_support_fraction``: fraction of the top-``support_fraction``
      boundary-weight pixels (the bECE support, per image) that are excluded;
    * ``excluded_pixel_fraction``: fraction of all pixels excluded.
    """
    z_clip = logits.detach().clamp(-zmax, zmax)
    excluded = (z_clip.abs() < zeta).to(boundary_weight.dtype)
    wb = boundary_weight.detach()
    weight_frac = (wb * excluded).sum() / wb.sum().clamp_min(1e-12)
    flat_w = wb.flatten(1)
    k = max(1, int(round(support_fraction * flat_w.shape[1])))
    top_idx = flat_w.topk(k, dim=1).indices
    support_excl = excluded.flatten(1).gather(1, top_idx).mean()
    return {
        "mask/excluded_weight_fraction": weight_frac,
        "mask/excluded_support_fraction": support_excl,
        "mask/excluded_pixel_fraction": excluded.mean(),
    }


def amortization_gap_diagnostics(
    alpha_hat: torch.Tensor,
    alpha_star: torch.Tensor,
    boundary_weight: torch.Tensor,
    logits: torch.Tensor,
    zeta: float,
    zmax: float = 8.0,
) -> Dict[str, torch.Tensor]:
    """Distance between the deployed scale and the detached optimum (logging only).

    ``gap/rho_weighted_abs`` is sum rho |alpha_hat - alpha*| / sum rho with the
    identifiability mask rho = w_b 1{|z_clip| >= zeta} of Eq. (12): the part of
    the amortization error the explicit loss acts on. ``gap/boundary_abs`` uses
    w_b alone. Computed for every arm with a projector, including task-only
    E04, so that Proposition 5.4 (the task loss already drives alpha_hat toward
    alpha*) can be checked directly.
    """
    a_hat = alpha_hat.detach().float()
    a_star = alpha_star.detach().float()
    wb = boundary_weight.detach().float()
    z_clip = logits.detach().float().clamp(-zmax, zmax)
    rho = wb * (z_clip.abs() >= zeta).float()
    diff = (a_hat - a_star).abs()
    return {
        "gap/rho_weighted_abs": (rho * diff).sum() / rho.sum().clamp_min(1e-12),
        "gap/boundary_abs": (wb * diff).sum() / wb.sum().clamp_min(1e-12),
        "gap/alpha_hat_boundary_mean": (wb * a_hat).sum() / wb.sum().clamp_min(1e-12),
        "gap/alpha_star_boundary_mean": (wb * a_star).sum() / wb.sum().clamp_min(1e-12),
    }
