"""Hardware, software and repository-state detection.

Everything here is read-only. Results are plain dictionaries so they can be
serialised directly into experiment manifests.
"""

from __future__ import annotations

import importlib.metadata
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from llmlab.paths import ROOT

TRACKED_PACKAGES = (
    "torch",
    "transformers",
    "accelerate",
    "bitsandbytes",
    "huggingface-hub",
    "safetensors",
    "tokenizers",
    "numpy",
    "pandas",
    "psutil",
    "pyyaml",
    "nvidia-ml-py",
)


def _run(cmd: list[str], cwd: Path | None = None) -> str | None:
    try:
        completed = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def git_info(repo: Path = ROOT) -> dict[str, Any]:
    """Return the current commit and whether the working tree is dirty."""
    commit = _run(["git", "rev-parse", "HEAD"], cwd=repo)
    status = _run(["git", "status", "--porcelain"], cwd=repo)
    return {
        "commit": commit,
        "dirty": bool(status) if status is not None else None,
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo),
    }


def software_versions() -> dict[str, Any]:
    """Return Python and tracked package versions (None when absent)."""
    versions: dict[str, Any] = {
        "python": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
    }
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    try:
        import torch

        versions["torch_cuda"] = torch.version.cuda
        versions["cudnn"] = (
            torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
        )
    except ImportError:
        pass
    return versions


def _cpu_name() -> str:
    if sys.platform == "win32":
        out = _run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor).Name",
            ]
        )
        if out:
            return out.splitlines()[0].strip()
    elif sys.platform == "linux":
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def _nvidia_driver() -> str | None:
    out = _run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
    )
    return out.splitlines()[0].strip() if out else None


def gpu_info() -> list[dict[str, Any]]:
    """Describe visible CUDA devices via PyTorch (empty list when unavailable)."""
    try:
        import torch
    except ImportError:
        return []
    if not torch.cuda.is_available():
        return []
    devices = []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        free, total = torch.cuda.mem_get_info(index)
        devices.append(
            {
                "index": index,
                "name": props.name,
                "compute_capability": f"{props.major}.{props.minor}",
                "total_memory_mib": round(total / 2**20, 1),
                "free_memory_mib": round(free / 2**20, 1),
                "multiprocessors": props.multi_processor_count,
                "bf16_supported": bool(torch.cuda.is_bf16_supported()),
            }
        )
    return devices


def detect_hardware(disk_path: Path = ROOT) -> dict[str, Any]:
    """Return a snapshot of the host's CPU, RAM, disk and GPU state."""
    import psutil

    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(disk_path)
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu": _cpu_name(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gib": round(vm.total / 2**30, 2),
        "ram_available_gib": round(vm.available / 2**30, 2),
        "disk_free_gib": round(disk.free / 2**30, 2),
        "nvidia_driver": _nvidia_driver(),
        "gpus": gpu_info(),
        "power_plugged": _power_plugged(),
    }


def _power_plugged() -> bool | None:
    """Laptop AC state. Battery operation changes GPU clocks and power limits."""
    try:
        import psutil

        battery = psutil.sensors_battery()
    except (ImportError, AttributeError, NotImplementedError):
        return None
    return None if battery is None else bool(battery.power_plugged)


def environment_snapshot() -> dict[str, Any]:
    """Full snapshot recorded in every experiment manifest."""
    return {
        "hardware": detect_hardware(),
        "software": software_versions(),
        "git": git_info(),
    }
