"""Install the optional Phase 3 evaluation dependencies into the existing uv environment.

Installed with ``uv pip install`` into the existing ``.venv``: this does **not** re-resolve the project and does not
touch ``pyproject.toml`` or ``uv.lock``, so the committed lockfile and the pinned torch/CUDA build are preserved
(verified by hashing both files before and after). Versions are recorded for provenance.

Packages: pyarrow (parquet), plus the IFEval reference requirements langdetect, nltk (with punkt), absl-py, immutabledict.

Usage: uv run python scripts/install_eval_deps.py
Writes results/environment/eval_dependencies.json; exit 0 only if every package imports and torch is unchanged.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGES = ["pyarrow", "langdetect", "nltk", "absl-py", "immutabledict"]
IMPORTS = {"pyarrow": "pyarrow", "langdetect": "langdetect", "nltk": "nltk", "absl-py": "absl", "immutabledict": "immutabledict"}
NLTK_DATA = ["punkt", "punkt_tab"]


def sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def torch_info() -> dict:
    code = ("import json,torch;print(json.dumps({'torch':torch.__version__,'cuda':torch.version.cuda,"
            "'cudnn':torch.backends.cudnn.version(),'cuda_available':torch.cuda.is_available()}))")
    p = subprocess.run(["uv", "run", "python", "-c", code], cwd=ROOT, capture_output=True, text=True)
    try:
        return json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"error": (p.stdout + p.stderr)[-300:]}


def main() -> int:
    report = {"at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "packages": PACKAGES,
              "method": "uv pip install into the existing .venv (no re-resolution; pyproject.toml and uv.lock untouched)",
              "lock_sha256_before": sha(ROOT / "uv.lock"), "pyproject_sha256_before": sha(ROOT / "pyproject.toml"),
              "torch_before": torch_info()}
    install = subprocess.run(["uv", "pip", "install", *PACKAGES], cwd=ROOT, capture_output=True, text=True)
    report["install_returncode"] = install.returncode
    report["install_tail"] = ((install.stdout or "") + (install.stderr or "")).strip().splitlines()[-6:]
    data_results = {}
    for name in NLTK_DATA:
        p = subprocess.run(["uv", "run", "python", "-c", f"import nltk;print(nltk.download('{name}'))"],
                           cwd=ROOT, capture_output=True, text=True)
        data_results[name] = (p.stdout or p.stderr).strip().splitlines()[-1][:120] if (p.stdout or p.stderr) else ""
    report["nltk_data"] = data_results
    check = ("import importlib, importlib.metadata as md, json\n"
             "out={}\n"
             f"for pkg, mod in {json.dumps(IMPORTS)}.items():\n"
             "    try:\n"
             "        importlib.import_module(mod)\n"
             "        out[pkg]=md.version(pkg)\n"
             "    except Exception as e:\n"
             "        out[pkg]=f'FAILED: {type(e).__name__}: {e}'\n"
             "try:\n"
             "    import nltk.data; nltk.data.find('tokenizers/punkt'); out['nltk_punkt']='present'\n"
             "except Exception as e:\n"
             "    out['nltk_punkt']=f'FAILED: {type(e).__name__}'\n"
             "print(json.dumps(out))")
    p = subprocess.run(["uv", "run", "python", "-c", check], cwd=ROOT, capture_output=True, text=True)
    try:
        versions = json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        versions = {"error": (p.stdout + p.stderr)[-300:]}
    report["versions"] = versions
    report["torch_after"] = torch_info()
    report["lock_sha256_after"] = sha(ROOT / "uv.lock")
    report["pyproject_sha256_after"] = sha(ROOT / "pyproject.toml")
    report["lockfile_unchanged"] = report["lock_sha256_before"] == report["lock_sha256_after"]
    report["pyproject_unchanged"] = report["pyproject_sha256_before"] == report["pyproject_sha256_after"]
    report["torch_unchanged"] = report["torch_before"] == report["torch_after"]
    report["all_importable"] = (all(not str(v).startswith("FAILED") for k, v in versions.items() if k != "error")
                                and "error" not in versions and report["torch_unchanged"])
    out = ROOT / "results" / "environment"
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval_dependencies.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("all_importable", "versions", "torch_unchanged", "lockfile_unchanged")}, indent=1))
    return 0 if report["all_importable"] else 1


if __name__ == "__main__":
    sys.exit(main())
