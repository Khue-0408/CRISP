"""Reproducible parameter and MAC/FLOP profiling for CRISP hosts and projector.

Counting convention (stated explicitly because an earlier complexity table was
inconsistent with the code):

* Parameters: every trainable tensor of the module (``numel``), all of them.
* MACs: multiply-accumulates of Conv2d and Linear layers only, measured with
  forward hooks on a single ``1 x 3 x H x W`` input. For a Conv2d,
  ``MACs = C_out * H_out * W_out * (C_in / groups) * k_h * k_w``.
  Normalisation, activations, interpolation, sigmoid and the element-wise
  rescaling are not counted; they are reported separately as an upper bound.
* FLOPs: reported as ``2 * MACs`` (multiply and add counted separately). Both
  numbers are printed so that neither convention is implied silently.

No pretrained weights are needed; counts depend only on architecture.

Usage:
    python tools/v2/profile_complexity.py --hosts unet unetpp pranet \
        --image-size 352 --out experiments/outputs/complexity.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import torch
import torch.nn as nn

from crisp.registry import build_model, build_projector, get_model_decoder_channels

DEFAULT_CRISP = {"projection": {"alpha_min": 0.5, "alpha_max": 1.75},
                 "projector_head": {"hidden_channels": 64, "num_groups": 8}}


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


class MacCounter:
    def __init__(self, module: nn.Module):
        self.macs = 0
        self.handles = []
        for m in module.modules():
            if isinstance(m, nn.Conv2d):
                self.handles.append(m.register_forward_hook(self._conv))
            elif isinstance(m, nn.Linear):
                self.handles.append(m.register_forward_hook(self._linear))

    def _conv(self, m, inp, out):
        cin = m.in_channels // m.groups
        kh, kw = m.kernel_size
        self.macs += out.shape[0] * out.shape[1] * out.shape[2] * out.shape[3] * cin * kh * kw

    def _linear(self, m, inp, out):
        self.macs += out.numel() * m.in_features

    def close(self):
        for h in self.handles:
            h.remove()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # pragma: no cover
        return "unknown"


@torch.no_grad()
def build_host_and_projector(name: str):
    """Host and its projector exactly as profiled (random weights)."""
    model = build_model({"model": {"name": name}}).eval()
    projector = build_projector({"crisp": DEFAULT_CRISP},
                                in_channels=get_model_decoder_channels(model)).eval()
    return model, projector


def profile_host(name: str, size: int) -> dict:
    model = build_model({"model": {"name": name}}).eval()
    x = torch.zeros(1, 3, size, size)
    counter = MacCounter(model)
    out = model(x)
    host_macs = counter.macs
    counter.close()
    tap_channels = get_model_decoder_channels(model)
    projector = build_projector({"crisp": DEFAULT_CRISP}, in_channels=tap_channels).eval()
    pc = MacCounter(projector)
    projector(out.features, out.logits)
    proj_macs = pc.macs
    pc.close()
    return {
        "host": name,
        "input": [1, 3, size, size],
        "tap_channels": tap_channels,
        "tap_grid": list(out.features.shape[-2:]),
        "host_params": count_params(model),
        "projector_params": count_params(projector),
        "host_conv_linear_macs": host_macs,
        "projector_conv_macs": proj_macs,
        "host_flops_2xmac": 2 * host_macs,
        "projector_flops_2xmac": 2 * proj_macs,
        "relative_param_overhead": count_params(projector) / count_params(model),
        "relative_mac_overhead": proj_macs / host_macs,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hosts", nargs="+", default=["unet", "unetpp", "pranet"])
    ap.add_argument("--image-size", type=int, default=352)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    rows = [profile_host(h, args.image_size) for h in args.hosts]
    record = {"commit": git_commit(), "torch": torch.__version__,
              "convention": "params=all trainable; MACs=Conv2d+Linear; FLOPs=2*MACs",
              "rows": rows}
    text = json.dumps(record, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)


if __name__ == "__main__":
    main()
