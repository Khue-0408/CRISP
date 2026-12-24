"""Inference latency and peak memory, host alone versus host + projector.

    python tools/v2/benchmark_cost.py --hosts unet unetpp pranet --out cost.json

Protocol (Appendix "Cost measurement"): batch 1, 352x352, eval mode, no grad,
fp32; 50 warm-up iterations, then 300 timed iterations each measured with CUDA
events; median and inter-quartile range are reported. Peak memory is
torch.cuda.max_memory_allocated after reset, per mode. Random weights are used:
latency does not depend on weight values. Refuses to run on CPU unless
--allow-cpu is given (CPU numbers are for smoke tests only and are labelled).
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from profile_complexity import build_host_and_projector  # type: ignore  # noqa: E402
from crisp.modules.calibration import calibrate_logits_with_alpha  # noqa: E402


def time_mode(model, projector, x, warmup: int, iters: int, device) -> dict:
    def step():
        out = model(x)
        if projector is not None:
            alpha = projector(out.features, out.logits)
            calibrate_logits_with_alpha(out.logits, alpha)
    with torch.no_grad():
        for _ in range(warmup):
            step()
        times = []
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
            for _ in range(iters):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                step()
                end.record()
                torch.cuda.synchronize()
                times.append(start.elapsed_time(end))
            peak = torch.cuda.max_memory_allocated(device) / 2 ** 20
        else:
            import time
            for _ in range(iters):
                t0 = time.perf_counter()
                step()
                times.append((time.perf_counter() - t0) * 1e3)
            peak = float("nan")
    q = statistics.quantiles(times, n=4)
    return {"median_ms": statistics.median(times), "q1_ms": q[0], "q3_ms": q[2], "peak_mem_mb": peak,
            "iters": iters, "warmup": warmup}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hosts", nargs="+", default=["unet", "unetpp", "pranet"])
    ap.add_argument("--image-size", type=int, default=352)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.allow_cpu:
        raise SystemExit("CUDA not available: refusing to report latency (use --allow-cpu for a smoke test).")
    torch.backends.cudnn.benchmark = False
    x = torch.randn(1, 3, args.image_size, args.image_size, device=device)
    rows = []
    for host in args.hosts:
        model, projector = build_host_and_projector(host)
        model, projector = model.to(device).eval(), projector.to(device).eval()
        alone = time_mode(model, None, x, args.warmup, args.iters, device)
        both = time_mode(model, projector, x, args.warmup, args.iters, device)
        rows.append({"host": host, "host_only": alone, "host_plus_projector": both,
                     "latency_overhead_ms": both["median_ms"] - alone["median_ms"]})
    report = {"device": torch.cuda.get_device_name(0) if device.type == "cuda" else f"CPU ({platform.processor()})",
              "smoke_test_cpu": device.type != "cuda", "torch": torch.__version__,
              "cuda": torch.version.cuda, "image_size": args.image_size, "rows": rows}
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
