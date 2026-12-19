"""Canonical repository paths (cross-platform, resolved from this file)."""

from __future__ import annotations

from pathlib import Path

ROOT: Path = Path(__file__).resolve().parents[2]
CONFIG_DIR: Path = ROOT / "configs"
MODEL_REGISTRY: Path = CONFIG_DIR / "models.yaml"
EXPERIMENT_CONFIG_DIR: Path = CONFIG_DIR / "experiments"
RESULTS_DIR: Path = ROOT / "results"
RUNS_DIR: Path = RESULTS_DIR / "runs"
HISTORICAL_CHECKSUMS: Path = RESULTS_DIR / "HISTORICAL_CHECKSUMS.sha256"
