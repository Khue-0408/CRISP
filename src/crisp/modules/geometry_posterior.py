"""Teacher-free, annotation-geometry posterior used by the CRISP v2 controls.

The geometry posterior replaces the teacher consensus ``p_T`` with a soft
probability derived only from the annotation:

    s(u)   = +d(u, dy) if y(u) = 1,   -d(u, dy) otherwise
    p_G(u) = sigmoid( s(u) / tau_g )

where ``d`` is the unsigned Euclidean distance to the annotation contour, at
the training resolution. ``p_G`` equals 0.5 on the contour and approaches the
hard label away from it. Substituting ``p_G`` for ``p_T`` in the boundary
posterior target keeps the boundary weighting, the target formula, the family,
the solver and the amortization identical, and removes only the teacher. This
is the matched teacher-free control.

It is deliberately distinct from ``lambda = 0``, which removes the teacher *and*
the boundary weighting of the task loss at the same time.
"""
from __future__ import annotations

import torch

from crisp.modules.boundary import compute_distance_to_boundary


def signed_distance_to_boundary(mask: torch.Tensor) -> torch.Tensor:
    """Signed distance, positive inside the foreground. Shape [B,1,H,W]."""
    dist = compute_distance_to_boundary(mask).to(mask.device, torch.float32)
    sign = torch.where(mask > 0.5, torch.ones_like(dist), -torch.ones_like(dist))
    return sign * dist


def geometry_posterior(mask: torch.Tensor, tau_g: float) -> torch.Tensor:
    """Annotation-only soft posterior p_G in [0, 1]. Detached."""
    if tau_g <= 0:
        raise ValueError(f"tau_g must be positive, got {tau_g}.")
    return torch.sigmoid(signed_distance_to_boundary(mask.float()) / tau_g).detach()
