"""Controlled corruptions for teacher-robustness and annotation-noise studies.

Every corruption is deterministic given
(experiment seed, stable image id), applied on the training split only, and
never touches evaluation masks.

Teacher corruptions (applied to teacher probability maps p_m):
  * ``displacement``  -- systematic boundary shift: grey dilation (+r) or
                          erosion (-r) of the probability map, radius r pixels;
  * ``omission``      -- localized omission: the probability inside k boxes of
                          side s, centred on random pixels the teacher(s) call
                          foreground (p > 0.5), is set to 0 (missed lesion
                          parts). Uniformly placed boxes would mostly fall on
                          background and leave the teacher unchanged;
  * correlated mode   -- the *same* corruption (same RNG draw) is applied to
                          every teacher, producing errors that consensus cannot
                          detect; independent mode draws per teacher.

Joint annotation noise (applied to the training mask y before both the target
and the boundary field are built):
  * contour noise   -- random dilation/erosion with radius in [-r, r];
  * label flips     -- k boxes centred on random annotation-boundary pixels,
                       inside which y is inverted.
The perturbation of an image is a function of (seed, image id) only, so each
training image carries one fixed noisy annotation across epochs.
"""
from __future__ import annotations

import hashlib
from typing import Sequence

import torch
import torch.nn.functional as F


def _generator(seed: int, key: str) -> torch.Generator:
    digest = hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()
    g = torch.Generator()
    g.manual_seed(int(digest[:15], 16))
    return g


def _morph(x: torch.Tensor, radius: int) -> torch.Tensor:
    """Grey dilation (radius > 0) or erosion (radius < 0) with a square kernel."""
    if radius == 0:
        return x
    k = 2 * abs(radius) + 1
    if radius > 0:
        return F.max_pool2d(x, k, stride=1, padding=abs(radius))
    return -F.max_pool2d(-x, k, stride=1, padding=abs(radius))


def _boxes_mask(shape, n_boxes: int, side: int, g: torch.Generator) -> torch.Tensor:
    _, _, h, w = shape
    m = torch.zeros(1, 1, h, w)
    for _ in range(n_boxes):
        y0 = int(torch.randint(0, max(1, h - side), (1,), generator=g))
        x0 = int(torch.randint(0, max(1, w - side), (1,), generator=g))
        m[..., y0:y0 + side, x0:x0 + side] = 1
    return m


def _boxes_at(shape, candidates: torch.Tensor, n_boxes: int, side: int,
              g: torch.Generator) -> torch.Tensor:
    """Boxes of the given side centred on pixels drawn from a boolean candidate map.

    Falls back to uniform placement when the candidate map is empty.
    """
    idx = torch.nonzero(candidates.reshape(-1)).flatten()
    if idx.numel() == 0:
        return _boxes_mask(shape, n_boxes, side, g)
    _, _, h, w = shape
    m = torch.zeros(1, 1, h, w)
    half = side // 2
    for _ in range(n_boxes):
        flat = int(idx[int(torch.randint(0, idx.numel(), (1,), generator=g))])
        cy, cx = divmod(flat, w)
        m[..., max(0, cy - half):cy - half + side, max(0, cx - half):cx - half + side] = 1
    return m


def _contour(y: torch.Tensor) -> torch.Tensor:
    """One-pixel inner contour of a binary map [1, 1, H, W]."""
    return (y > 0.5) & ~(_morph((y > 0.5).float(), -1) > 0.5)


def corrupt_teachers(
    teacher_probs: Sequence[torch.Tensor],
    image_ids: Sequence[str],
    seed: int,
    kind: str,
    correlated: bool,
    radius: int = 5,
    n_boxes: int = 2,
    side: int = 48,
) -> list[torch.Tensor]:
    if kind not in {"displacement", "omission"}:
        raise ValueError(f"Unknown teacher corruption '{kind}'.")
    out = []
    consensus = torch.stack([p.detach().float().cpu() for p in teacher_probs], 0).mean(0)
    for m, prob in enumerate(teacher_probs):
        maps = []
        for b, image_id in enumerate(image_ids):
            key = image_id if correlated else f"{image_id}#teacher{m}"
            g = _generator(seed, key)
            x = prob[b:b + 1].detach().float().cpu()
            if kind == "displacement":
                sign = 1 if int(torch.randint(0, 2, (1,), generator=g)) else -1
                x = _morph(x, sign * radius)
            else:
                # correlated: the same boxes for every teacher, placed on the consensus
                # foreground; independent: per-teacher boxes on that teacher's foreground
                ref = consensus[b:b + 1] if correlated else x
                x = x * (1 - _boxes_at(x.shape, ref > 0.5, n_boxes, side, g))
            maps.append(x.to(prob.device, prob.dtype))
        out.append(torch.cat(maps, 0))
    return out


def corrupt_annotation(
    mask: torch.Tensor,
    image_ids: Sequence[str],
    seed: int,
    max_radius: int = 3,
    n_flip_boxes: int = 1,
    flip_side: int = 24,
) -> torch.Tensor:
    """Joint contour + pixel-label noise for *training* masks only."""
    out = []
    for b, image_id in enumerate(image_ids):
        g = _generator(seed, f"annotation:{image_id}")
        y = mask[b:b + 1].detach().float().cpu()
        r = int(torch.randint(-max_radius, max_radius + 1, (1,), generator=g))
        y = _morph(y, r)
        if n_flip_boxes > 0:
            flip = _boxes_at(y.shape, _contour(y), n_flip_boxes, flip_side, g)
            y = y * (1 - flip) + (1 - y) * flip
        out.append((y > 0.5).to(mask.device, mask.dtype))
    return torch.cat(out, 0)
