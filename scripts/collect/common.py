"""Shared helpers for the TokenSim collection scripts (torch is imported lazily)."""

from __future__ import annotations

import platform
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from TokenSim.operator_data.manifest import ShapeManifest

TORCH_DTYPES = {
    "fp16": "float16",
    "bf16": "bfloat16",
    "fp32": "float32",
    "int8": "int8",
    "fp8": "float8_e4m3fn",
}


def torch_dtype(name: str):
    # deferred optional: GPU collection requires PyTorch.
    import torch  # noqa: PLC0415

    return getattr(torch, TORCH_DTYPES[name])


def time_kernel(fn: Callable[[], Any], *, warmup: int = 5, iters: int = 20) -> float:
    """Median wall time of ``fn`` in microseconds, measured with CUDA events."""
    # deferred optional: GPU collection requires PyTorch.
    import torch  # noqa: PLC0415

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000.0)
    return statistics.median(times)


def environment_record() -> dict[str, str]:
    # deferred optional: GPU collection requires PyTorch.
    import torch  # noqa: PLC0415

    record = {
        "device_name": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": str(torch.version.cuda),
        "python": platform.python_version(),
    }
    try:
        record["driver"] = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=driver_version,clocks.sm,clocks.mem",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
    except Exception:
        record["driver"] = "unknown"
    return record


def manifest_keys(manifest_path: str, table: str) -> list[dict[str, Any]]:
    manifest = ShapeManifest.load(manifest_path)
    return list(manifest.keys.get(table, []))
