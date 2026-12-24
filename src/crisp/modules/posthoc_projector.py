"""Post-hoc spatial calibration with the CRISP projector architecture (C04).

The strongest fair post-hoc competitor of CRISP: exactly the deployed head,
``CRISPProjectorHead(C_b)`` on ``(F_b, z)`` with the same interval
``[alpha_min, alpha_max]``, but trained after the fact on a frozen baseline
(E00) by pixel NLL on the 145 source-validation images. Capacity, inputs and
output family are those of CRISP; only the moment and the signal of training
differ. It uses no teacher, no boundary weight, and at application time no label
or target statistic. ``alpha > 0`` leaves the 0.5 mask unchanged.

Overfitting control on 145 images:
* the head starts exactly at the identity (alpha = 1 everywhere);
* AdamW weight decay and a small prior ``kappa (alpha - 1)^2``;
* the number of epochs is chosen by grouped 5-fold cross-validation inside the
  145 images (held-out pixel NLL; 0 epochs, i.e. the identity, is admissible);
  frames of one CVC-ClinicDB video always share a fold;
* the head is then refitted from the identity on all 145 images for that number
  of epochs.
"""
from __future__ import annotations

import copy
import math
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Sequence

import torch
import torch.nn.functional as F

from crisp.models.projector_head import CRISPProjectorHead


@dataclass(frozen=True)
class PosthocProjectorConfig:
    hidden_channels: int = 64
    alpha_min: float = 0.50
    alpha_max: float = 1.75
    lr: float = 5e-4
    weight_decay: float = 1e-2
    identity_prior: float = 1e-2
    batch_size: int = 12
    max_epochs: int = 50
    folds: int = 5
    seed: int = 0


def build_identity_head(channels: int, cfg: PosthocProjectorConfig) -> CRISPProjectorHead:
    """The CRISP head with alpha = 1 at every pixel for every input."""
    head = CRISPProjectorHead(channels, hidden_channels=cfg.hidden_channels,
                              alpha_min=cfg.alpha_min, alpha_max=cfg.alpha_max)
    share = (1.0 - cfg.alpha_min) / (cfg.alpha_max - cfg.alpha_min)
    torch.nn.init.zeros_(head.head.weight)
    torch.nn.init.constant_(head.head.bias, math.log(share / (1.0 - share)))
    return head


def grouped_folds(groups: Sequence[str], k: int, seed: int) -> list[list[int]]:
    """Split indices into k folds of similar size without splitting a group."""
    members: dict[str, list[int]] = defaultdict(list)
    for index, group in enumerate(groups):
        members[group].append(index)
    if len(members) < k:
        raise ValueError(f"{len(members)} groups cannot fill {k} folds.")
    order = sorted(members)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda g: -len(members[g]))       # stable: ties stay shuffled
    folds: list[list[int]] = [[] for _ in range(k)]
    for group in order:
        min(folds, key=len).extend(members[group])
    return [sorted(fold) for fold in folds]


def _nll(head, features, logits, masks) -> tuple[torch.Tensor, torch.Tensor]:
    alpha = head(features, logits)
    return F.binary_cross_entropy_with_logits(alpha * logits, masks), alpha


def _train_epoch(head, opt, data, indices, cfg, rng, device) -> None:
    features, logits, masks = data
    order = list(indices)
    rng.shuffle(order)
    head.train()
    for start in range(0, len(order), cfg.batch_size):
        idx = order[start:start + cfg.batch_size]
        opt.zero_grad()
        nll, alpha = _nll(head, features[idx].to(device), logits[idx].to(device), masks[idx].to(device))
        (nll + cfg.identity_prior * (alpha - 1.0).pow(2).mean()).backward()
        opt.step()


@torch.no_grad()
def _held_out_nll(head, data, indices, cfg, device) -> float:
    """Sum over images of the mean pixel NLL."""
    features, logits, masks = data
    head.eval()
    total = 0.0
    for start in range(0, len(indices), cfg.batch_size):
        idx = indices[start:start + cfg.batch_size]
        nll, _ = _nll(head, features[idx].to(device), logits[idx].to(device), masks[idx].to(device))
        total += float(nll) * len(idx)
    return total


def _optimizer(head, cfg):
    return torch.optim.AdamW(head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)


def fit_posthoc_projector(
    features: torch.Tensor, logits: torch.Tensor, masks: torch.Tensor,
    groups: Sequence[str], cfg: PosthocProjectorConfig, device: torch.device,
) -> tuple[CRISPProjectorHead, dict]:
    """Choose the epoch count by grouped CV, refit on everything, return the head and a record."""
    n = len(groups)
    if not (features.shape[0] == logits.shape[0] == masks.shape[0] == n):
        raise ValueError("features, logits, masks and groups must describe the same images.")
    data = (features.float(), logits.float(), masks.float())
    torch.manual_seed(cfg.seed)
    initial = build_identity_head(features.shape[1], cfg)
    folds = grouped_folds(groups, cfg.folds, cfg.seed)
    curve = [0.0] * (cfg.max_epochs + 1)             # curve[e]: CV NLL after e epochs
    for k, held_out in enumerate(folds):
        train = sorted(set(range(n)) - set(held_out))
        head = copy.deepcopy(initial).to(device)
        opt, rng = _optimizer(head, cfg), random.Random(cfg.seed * 1000 + k)
        curve[0] += _held_out_nll(head, data, held_out, cfg, device) / n
        for epoch in range(1, cfg.max_epochs + 1):
            _train_epoch(head, opt, data, train, cfg, rng, device)
            curve[epoch] += _held_out_nll(head, data, held_out, cfg, device) / n
    best = min(range(len(curve)), key=lambda e: (curve[e], e))
    head = copy.deepcopy(initial).to(device)
    opt, rng = _optimizer(head, cfg), random.Random(cfg.seed * 1000 + 999)
    for _ in range(best):
        _train_epoch(head, opt, data, range(n), cfg, rng, device)
    head.eval()
    record = {**asdict(cfg), "selected_epochs": best, "cv_nll": curve,
              "fold_sizes": [len(f) for f in folds], "groups": len(set(groups)),
              "parameters": sum(p.numel() for p in head.parameters()), "fit_split": "source_val"}
    return head, record


@torch.no_grad()
def apply_posthoc_projector(head: CRISPProjectorHead, features: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """Calibrated probability; the signature has no label argument by design."""
    return torch.sigmoid(head(features.float(), logits.float()) * logits.float())
