"""Native training losses for the source-only teachers (experiments T01, T02).

The manuscript retrains each default teacher on the 1305-image source-train
split "with the training recipe of the original authors where it is
specified". The loss is the part of that recipe that cannot be expressed by the
student pipeline, so it is reproduced here from the vendored baselines:

* UACANet-L (``1_baseline/UACANet/lib/UACANet.py``): ``bce_iou_loss`` summed
  over the four decoder outputs ``out5, out4, out3, out2`` (pixelwise BCE).
* Polyp-PVT (``1_baseline/Polyp-PVT/Train.py``): ``structure_loss(P1) +
  structure_loss(P2)`` with both maps upsampled to the input size. The original
  passes the legacy ``reduce='none'``, which PyTorch treats as a scalar-mean
  BCE; that behaviour is kept, exactly as for PraNet's native side losses.

All arithmetic is float32 regardless of autocast.
"""

from __future__ import annotations

from typing import Callable, Dict

import torch
import torch.nn.functional as F

from crisp.modules.losses import pranet_native_structure_loss

NativeLoss = Callable[[torch.nn.Module, torch.Tensor, torch.Tensor], Dict[str, torch.Tensor]]


def uacanet_bce_iou_loss(pred: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Float32 port of UACANet ``lib/optim/losses.py::bce_iou_loss``."""
    pred = pred.float()
    mask = mask.float()
    weight = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    bce = F.binary_cross_entropy_with_logits(pred, mask, reduction="none")
    prob = torch.sigmoid(pred)
    inter = prob * mask
    union = prob + mask
    iou = 1 - (inter + 1) / (union - inter + 1)
    weighted_bce = (weight * bce).sum(dim=(2, 3)) / weight.sum(dim=(2, 3))
    weighted_iou = (weight * iou).sum(dim=(2, 3)) / weight.sum(dim=(2, 3))
    return (weighted_bce + weighted_iou).mean()


def _uacanet_native(model: torch.nn.Module, images: torch.Tensor, masks: torch.Tensor) -> Dict[str, torch.Tensor]:
    baseline = getattr(model, "model", model)
    out = baseline({"image": images, "gt": masks.float()})
    maps = {"out5": out["debug"][0], "out4": out["debug"][1], "out3": out["debug"][2], "out2": out["pred"]}
    terms = {f"native/{k}": uacanet_bce_iou_loss(v, masks) for k, v in maps.items()}
    return {"loss": sum(terms.values()), **terms}


def _polyp_pvt_native(model: torch.nn.Module, images: torch.Tensor, masks: torch.Tensor) -> Dict[str, torch.Tensor]:
    out = model(images)
    if not out.aux or set(out.aux) != {"prediction1", "prediction2"}:
        raise ValueError("Polyp-PVT adapter must expose prediction1 and prediction2.")
    size = masks.shape[2:]
    terms = {}
    for key in ("prediction1", "prediction2"):
        pred = F.interpolate(out.aux[key].float(), size=size, mode="bilinear", align_corners=False)
        terms[f"native/{key}"] = pranet_native_structure_loss(pred, masks.float())
    return {"loss": sum(terms.values()), **terms}


_REGISTRY: Dict[str, NativeLoss] = {
    "uacanet_bce_iou": _uacanet_native,
    "polyp_pvt_structure": _polyp_pvt_native,
}


def build_teacher_native_loss(name: str) -> NativeLoss:
    try:
        return _REGISTRY[name]
    except KeyError as exc:
        raise ValueError(f"Unknown teacher native loss {name!r}; expected one of {sorted(_REGISTRY)}.") from exc
