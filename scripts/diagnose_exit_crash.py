"""Minimal, bounded reproduction of the Phase 2D-F exit-time native crash (0xC0000005, torch_cpu.dll).

Each variant runs in its own subprocess so a native crash cannot affect this driver. Exit codes, the last output
lines and (via PYTHONFAULTHANDLER) any Python-level fault trace are recorded. Fixed repetitions; not a retry loop.

Usage:  uv run python scripts/diagnose_exit_crash.py [--reps 3]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

PRE = """
import torch
from torch.profiler import profile, ProfilerActivity
q = torch.randn(1, 14, 2048, 64, device='cuda', dtype=torch.float16)
f = lambda: torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
f(); torch.cuda.synchronize()
"""
VARIANTS = {
    "control_no_profiler": PRE + "for _ in range(5):\n    f(); torch.cuda.synchronize()\nprint('done')\n",
    "profiler_cpu_cuda": PRE + ("for _ in range(5):\n    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:\n"
                                "        f(); torch.cuda.synchronize()\n    p.key_averages()\nprint('done')\n"),
    "profiler_cpu_only": PRE + ("for _ in range(5):\n    with profile(activities=[ProfilerActivity.CPU]) as p:\n"
                                "        f(); torch.cuda.synchronize()\n    p.key_averages()\nprint('done')\n"),
    "memory_history_only": PRE + ("torch.cuda.memory._record_memory_history(max_entries=200000, stacks='python')\n"
                                  "f(); torch.cuda.synchronize(); s = torch.cuda.memory._snapshot()\n"
                                  "torch.cuda.memory._record_memory_history(enabled=None)\nprint('done')\n"),
    "profiler_then_memory_history": PRE + ("with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:\n"
                                           "    f(); torch.cuda.synchronize()\np.key_averages()\n"
                                           "torch.cuda.memory._record_memory_history(max_entries=200000, stacks='python')\n"
                                           "f(); torch.cuda.synchronize(); s = torch.cuda.memory._snapshot()\n"
                                           "torch.cuda.memory._record_memory_history(enabled=None)\nprint('done')\n"),
}

LOAD = """
import torch
from llmlab.confirmatory import attention_backends as ab
from llmlab.loader import LoadConfig, load_model, unload
from llmlab.registry import get_model
"""
COMPONENTS = {
    "load_unload_model": LOAD + ("m = load_model(get_model(ab.MODEL_KEY), LoadConfig(precision='fp16', attn_implementation='sdpa'))\n"
                                 "unload(m)\nprint('done')\n"),
    "telemetry_sampler_only": ("import torch\nfrom llmlab.telemetry import TelemetrySampler\nx = torch.randn(512, 512, device='cuda')\n"
                               "with TelemetrySampler(interval_s=0.5) as s:\n    (x @ x).sum().item()\nprint('done')\n"),
    "preflight_capture_only": ("import torch\nfrom llmlab.preflight import capture\ntorch.zeros(1, device='cuda')\n"
                               "capture(manual={}, model_context=None, include_cpu_sample=True)\nprint('done')\n"),
    "host_cpu_describe_only": "import torch\nfrom llmlab.hostcpu import describe\ntorch.zeros(1, device='cuda')\ndescribe()\nprint('done')\n",
    "profile_stage_no_sampler": LOAD + ("ab.PLAN.update(ab.SMOKE_PLAN)\nab.profile_and_attribute(lambda r: None, None)\nprint('done')\n"),
    "profile_stage_with_sampler": LOAD + ("from llmlab.telemetry import TelemetrySampler\nab.PLAN.update(ab.SMOKE_PLAN)\n"
                                          "with TelemetrySampler(interval_s=0.5) as s:\n    ab.profile_and_attribute(lambda r: None, s)\nprint('done')\n"),
}

COL = "from llmlab.confirmatory import attention_backends as ab\nab.PLAN.update(ab.SMOKE_PLAN)\n"
BISECT = {
    "collect_unpatched": COL + "print(ab.collect())\n",
    "collect_without_profile_stage": COL + "ab.profile_and_attribute = lambda w, s: None\nprint(ab.collect())\n",
    "collect_without_timing_blocks": COL + "ab.run_block = lambda *a, **k: None\nprint(ab.collect())\n",
}

PRO = LOAD + "ab.PLAN.update(ab.SMOKE_PLAN)\n"
STAGE = "ab.profile_and_attribute(lambda r: None, None)\nprint('done')\n"
PAIRS = {
    "preflight_capture_then_profile_stage": PRO + "from llmlab.preflight import capture\ncapture(manual={}, model_context=None, include_cpu_sample=True)\n" + STAGE,
    "host_cpu_describe_then_profile_stage": PRO + "from llmlab.hostcpu import describe\ndescribe()\n" + STAGE,
    "code_state_then_profile_stage": PRO + "from llmlab.provenance import code_state\nimport tempfile, pathlib\ncode_state(pathlib.Path(tempfile.mkdtemp()) / 'u.diff')\n" + STAGE,
    "profile_stage_then_sampler_write_csv": PRO + ("from llmlab.telemetry import TelemetrySampler\nimport tempfile, pathlib\n"
        "with TelemetrySampler(interval_s=0.5) as s:\n    ab.profile_and_attribute(lambda r: None, s)\n"
        "    s.write_csv(pathlib.Path(tempfile.mkdtemp()) / 't.csv')\nprint('done')\n"),
}

NB = COL + "ab.run_block = lambda *a, **k: None\n"
P_CAP = "import llmlab.preflight as pf\npf.capture = lambda **k: {}\n"
P_DESC = "import llmlab.hostcpu as hc\nhc.describe = lambda: {}\n"
P_CODE = "import llmlab.provenance as pv\npv.code_state = lambda p: {}\n"
P_SAMP = ("import llmlab.telemetry as tl\nclass N:\n    def __init__(self, **k): pass\n    def __enter__(self): return self\n"
          "    def __exit__(self, *a): return False\n    def write_csv(self, p): pass\n    def __getattr__(self, n): return lambda *a, **k: None\n"
          "tl.TelemetrySampler = N\n")
RUN = "print(ab.collect())\n"
SETUP = {
    "noblocks_capture_patched": NB + P_CAP + RUN,
    "noblocks_describe_patched": NB + P_DESC + RUN,
    "noblocks_code_state_patched": NB + P_CODE + RUN,
    "noblocks_sampler_patched": NB + P_SAMP + RUN,
    "noblocks_all_four_patched": NB + P_CAP + P_DESC + P_CODE + P_SAMP + RUN,
}

DECIDE = {
    "A_noblocks_unpatched": NB + RUN,
    "B_noblocks_capture_patched": NB + P_CAP + RUN,
    "C_noblocks_unpatched_os_exit_after_flush": NB + "import os, sys\nprint(ab.collect(), flush=True)\nsys.stdout.flush(); sys.stderr.flush()\nos._exit(0)\n",
}

def _patch(*names):
    return "import llmlab.preflight as pf\n" + "".join(f"pf.{n} = lambda *a, **k: None\n" for n in names)


SUBSTEP = {
    "capture_without_torch_info": NB + _patch("_torch") + RUN,
    "capture_without_windows_gpu_memory": NB + _patch("_windows_gpu_memory") + RUN,
    "capture_without_nvml": NB + _patch("_nvml") + RUN,
    "capture_without_windows_power": NB + _patch("_windows_power") + RUN,
    "capture_without_host": NB + _patch("_host") + RUN,
}

FIX = {
    "F2_keep_nvml_initialised": NB + "import pynvml\npynvml.nvmlShutdown = lambda: None\n" + RUN,
    "F4_terminate_process_after_flush": NB + ("import sys, ctypes\nk = ctypes.windll.kernel32\nk.GetCurrentProcess.restype = ctypes.c_void_p\n"
                                              "k.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]\nprint(ab.collect(), flush=True)\n"
                                              "sys.stdout.flush(); sys.stderr.flush()\nk.TerminateProcess(k.GetCurrentProcess(), 0)\n"),
}


def versions() -> dict:
    import torch

    return {"python": sys.version.split()[0], "torch": torch.__version__, "torch_cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "device": torch.cuda.get_device_name(0)}


def main() -> int:
    from llmlab.benchlock import BenchmarkLockError, benchmark_lock

    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--set", choices=("simple", "components", "bisect", "pairs", "setup", "decide", "substep", "fix"), default="simple")
    args = ap.parse_args()
    out = ROOT / "results" / "diagnostics" / "phase2d_exit_crash" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True)
    results = []
    try:
        with benchmark_lock("exit_crash_repro"):
            for name, code in {"simple": VARIANTS, "components": COMPONENTS, "bisect": BISECT, "pairs": PAIRS, "setup": SETUP, "decide": DECIDE, "substep": SUBSTEP, "fix": FIX}[args.set].items():
                for rep in range(args.reps):
                    t0 = time.time()
                    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600,
                                       env={**os.environ, "PYTHONFAULTHANDLER": "1"}, cwd=ROOT)
                    rec = {"variant": name, "rep": rep, "exit_code": p.returncode, "hex": hex(p.returncode & 0xFFFFFFFF),
                           "seconds": round(time.time() - t0, 1), "printed_done": "done" in p.stdout,
                           "stderr_tail": p.stderr.strip().splitlines()[-4:]}
                    results.append(rec)
                    print(name, rep, rec["hex"], "done" if rec["printed_done"] else "-", flush=True)
                    (out / "repro.json").write_text(json.dumps({"versions": versions(), "results": results}, indent=1), encoding="utf-8")
                    time.sleep(5)
    except BenchmarkLockError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 7
    return 0


if __name__ == "__main__":
    sys.exit(main())
