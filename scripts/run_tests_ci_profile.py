"""Run the test suite the way .github/workflows/ci.yml does: GPU and optional libraries blocked.

CI installs only numpy, pyyaml and psutil, so every test that needs torch, CUDA, transformers, cached
model weights or the optional ``ifeval`` dependencies must skip rather than fail. This script reproduces
that locally *without touching the virtual environment*: it installs an import hook that raises
``ImportError`` for the blocked modules, then runs ``unittest discover`` in-process.

A test that passes here and under the full environment is portable; one that fails only here depends on a
library CI does not have.

Usage: uv run python scripts/run_tests_ci_profile.py [--tag ci] [--extra-blocked pkg,pkg]
Writes results/tests/<tag>.json (same shape as scripts/run_tests.py).
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

# Everything CI does not install. torch and friends are the GPU stack; the rest are optional groups.
BLOCKED = ("torch", "torchvision", "torchaudio", "transformers", "accelerate", "bitsandbytes", "safetensors",
           "huggingface_hub", "datasets", "pynvml", "nvidia", "triton",
           "langdetect", "nltk", "absl", "immutabledict", "pyarrow", "matplotlib", "scipy")


class BlockImports:
    """A meta path finder that refuses the blocked top-level modules and their submodules."""

    def __init__(self, blocked: tuple[str, ...]):
        self.blocked = blocked

    def find_module(self, fullname, path=None):  # legacy API, kept for older import machinery
        return self.find_spec(fullname, path)

    def find_spec(self, fullname, path=None, target=None):
        root = fullname.split(".")[0]
        if root in self.blocked:
            raise ImportError(f"module {fullname!r} is blocked by the CI profile "
                              f"(scripts/run_tests_ci_profile.py)")
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default="ci")
    ap.add_argument("--extra-blocked", default="")
    args = ap.parse_args(argv)
    blocked = BLOCKED + tuple(x for x in args.extra_blocked.split(",") if x)
    for name in list(sys.modules):
        if name.split(".")[0] in blocked:
            del sys.modules[name]
    sys.meta_path.insert(0, BlockImports(blocked))

    stream = io.StringIO()
    # Same discovery as CI: `python -m unittest discover -s tests` (top level dir is the start dir).
    suite = unittest.defaultTestLoader.discover(start_dir=str(ROOT / "tests"))
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    output = stream.getvalue()
    report = {
        "tag": args.tag,
        "profile": "ci (GPU and optional libraries blocked)",
        "blocked_modules": list(blocked),
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "ok": result.wasSuccessful(),
        "failed_tests": [str(t) for t, _ in list(result.failures) + list(result.errors)],
        "skipped_tests": sorted({str(t) for t, _ in result.skipped}),
    }
    out = ROOT / "results" / "tests"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.tag}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / f"{args.tag}.log").write_text(output, encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("tests_run", "failures", "errors", "skipped", "ok", "failed_tests")},
                     indent=1))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
