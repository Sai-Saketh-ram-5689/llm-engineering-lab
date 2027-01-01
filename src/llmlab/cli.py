"""Command-line interface: ``uv run llmlab <command>``.

Commands
--------
env                         Print hardware/software/git snapshot as JSON.
preflight [--manual K=V]    Capture the pre-experiment environment (explicit gaps).
models list                 List registry entries, cache state and weight estimates.
models check KEY            Compatibility + memory-fit estimate for one config.
models download KEY --yes   Download pinned weights (size and disk shown first).
perf run --config PATH      Run a performance experiment (``--resume RUN_DIR``).
summarize RUN_DIR           Rebuild derived summaries + validation for a run.
history verify              Verify historical result checksums.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Any

import yaml

from llmlab import paths


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


# ---------------------------------------------------------------- env / models
def cmd_env(_: argparse.Namespace) -> int:
    from llmlab.env import environment_snapshot

    print(json.dumps(environment_snapshot(), indent=2, default=str))
    return 0


def cmd_models_list(_: argparse.Namespace) -> int:
    from llmlab.memory import MIB, estimate_weight_bytes
    from llmlab.registry import load_registry, local_snapshot

    registry = load_registry()
    header = f"{'key':32} {'params':>8} {'status':12} {'license':11} {'cached':6} {'fp16 MiB':>9} {'nf4 MiB':>8}"
    print(header)
    print("-" * len(header))
    for key, spec in registry.items():
        cached = "yes" if local_snapshot(spec) else "no"
        fp16 = estimate_weight_bytes(spec, "fp16") / MIB
        nf4 = estimate_weight_bytes(spec, "fp16", "nf4") / MIB
        nf4_note = "" if spec.architecture_known else "*"
        print(
            f"{key:32} {spec.parameters / 1e9:7.2f}B {spec.status:12} {spec.license:11} "
            f"{cached:6} {fp16:9.0f} {nf4:7.0f}{nf4_note}"
        )
    print("\n* architecture unknown (gated); the NF4 estimate is a lower bound.")
    return 0


def cmd_models_check(args: argparse.Namespace) -> int:
    from llmlab.loader import LoadConfig, check_compatibility
    from llmlab.memory import estimate_fit
    from llmlab.registry import get_model, local_snapshot

    spec = get_model(args.key)
    cfg = LoadConfig(
        precision=args.precision,
        quantization=args.quantization,
        device=args.device,
        max_gpu_memory_mib=args.max_gpu_memory_mib,
    )
    available = None
    try:
        import torch

        if torch.cuda.is_available() and args.device != "cpu":
            available = torch.cuda.mem_get_info()[0] / 2**20
    except ImportError:
        pass
    estimate = estimate_fit(
        spec, args.precision, args.quantization, args.context, args.batch, available
    )
    report = {
        "model": spec.key,
        "repo_id": spec.repo_id,
        "revision": spec.revision,
        "license": spec.license,
        "cached_snapshot": str(local_snapshot(spec)) if local_snapshot(spec) else None,
        "load_config": cfg.__dict__,
        "problems": check_compatibility(spec, cfg),
        "estimate": estimate.__dict__,
        "disclaimer": "Planning estimate only; activation memory is heuristic.",
    }
    print(json.dumps(report, indent=2, default=str))
    return 0 if not report["problems"] else 2


DOWNLOAD_PATTERNS = [
    "*.json",
    "*.safetensors",
    "*.model",
    "*.txt",
    "*.jinja",
    "tokenizer*",
    "LICENSE*",
    "*.md",
]


def cmd_models_download(args: argparse.Namespace) -> int:
    from fnmatch import fnmatch

    from huggingface_hub import HfApi, snapshot_download

    from llmlab.registry import get_model

    from datetime import datetime, timezone

    from huggingface_hub import try_to_load_from_cache
    from huggingface_hub.constants import HF_HUB_CACHE

    spec = get_model(args.key)
    if spec.gated:
        print(f"Refusing: {spec.repo_id} is gated; gated models are not downloaded in this lab.")
        return 3
    info = HfApi().model_info(spec.repo_id, revision=spec.revision, files_metadata=True, token=False)
    files = [s for s in info.siblings if any(fnmatch(s.rfilename, p) for p in DOWNLOAD_PATTERNS)]
    size = sum((s.size or 0) for s in files)
    remaining_files = [s for s in files
                       if not isinstance(try_to_load_from_cache(spec.repo_id, s.rfilename, revision=spec.revision), str)]
    remaining = sum((s.size or 0) for s in remaining_files)
    # huggingface_hub writes each blob as <sha>.incomplete and renames it in place, so the steady-state
    # overhead is ~0. Budget the largest remaining file as transient overhead to stay conservative.
    overhead = max(((s.size or 0) for s in remaining_files), default=0)
    cache = Path(HF_HUB_CACHE)
    cache.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(cache).free
    lowest = free - remaining - overhead
    after = free - remaining
    plan = {"key": spec.key, "repo_id": spec.repo_id, "revision": spec.revision, "n_files": len(files),
            "total_gib": size / 2**30, "remaining_gib": remaining / 2**30, "temp_overhead_gib": overhead / 2**30,
            "free_now_gib": free / 2**30, "free_lowest_during_gib": lowest / 2**30,
            "free_after_gib": after / 2**30, "min_free_gib": args.min_free_gib, "cache": str(cache)}
    print(f"{spec.repo_id}@{spec.revision[:10]}: {len(files)} files, {size / 2**30:.3f} GiB "
          f"({remaining / 2**30:.3f} GiB not yet cached)")
    print(f"Free disk on the cache drive: {free / 2**30:.2f} GiB; lowest during download "
          f"{lowest / 2**30:.2f} GiB (incl. {overhead / 2**30:.3f} GiB temporary); after {after / 2**30:.2f} GiB")
    log = paths.RESULTS_DIR / "models" / "download_log.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)

    def record(event: str, **extra: object) -> None:
        with log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"t": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                 "event": event, **plan, **extra}) + "\n")

    if lowest < args.min_free_gib * 2**30:
        print(f"Refusing: would leave less than {args.min_free_gib} GiB free.")
        record("refused_disk")
        return 3
    if not args.yes:
        print("Dry run. Re-run with --yes to download.")
        return 0
    record("download_start")
    path = snapshot_download(
        spec.repo_id,
        revision=spec.revision,
        allow_patterns=DOWNLOAD_PATTERNS,
        token=False,
    )
    record("download_end", path=path, free_end_gib=shutil.disk_usage(cache).free / 2**30)
    print(f"Downloaded to {path}")
    return 0


def _parse_manual(items: list[str] | None) -> dict[str, str]:
    """Parse repeated ``KEY=VALUE`` options."""
    out: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"--manual expects KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        out[key.strip()] = value.strip()
    return out


def cmd_preflight(args: argparse.Namespace) -> int:
    from llmlab.preflight import capture

    if args.init_cuda:
        try:
            import torch

            if torch.cuda.is_available():
                torch.empty(1, device="cuda")
        except ImportError:
            pass
    report = capture(manual=_parse_manual(args.manual))
    print(json.dumps(report, indent=2, default=str))
    return 0


# ---------------------------------------------------------------- experiments
def cmd_perf_run(args: argparse.Namespace) -> int:
    from llmlab.analysis import write_perf_artifacts
    from llmlab.env import environment_snapshot
    from llmlab.experiments import perf
    from llmlab.tracking import RunStore

    config_path = Path(args.config)
    config = _load_yaml(config_path)
    plan = perf.build_plan(config)
    n_trials = sum(len(g.trials) for g in plan)
    print(f"Plan: {len(plan)} load group(s), {n_trials} measured trials")
    for group in plan:
        print(f"  {group.model_key:30} {group.load_config.label:28} {len(group.trials)} trials")
    if args.dry_run:
        return 0

    environment = environment_snapshot()
    if args.resume:
        store = RunStore.open(Path(args.resume), expected_config=config)
        print(f"Resuming {store.run_dir}")
    else:
        store = RunStore.create(
            config.get("name", config_path.stem),
            config,
            environment,
            experiment_type="inference_performance",
        )
        print(f"Run directory: {store.run_dir}")
    store.start_session(environment)

    try:
        counts = perf.run(config, store, manual=_parse_manual(args.manual))
    except perf.PreflightAbort as error:
        store.set_status("aborted_preflight", error=str(error))
        write_perf_artifacts(store)
        print(f"Aborted before/while measuring: {error}")
        return 6
    except KeyboardInterrupt:
        store.set_status("interrupted")
        write_perf_artifacts(store)
        print("\nInterrupted. Completed trials are saved; resume with --resume", store.run_dir)
        return 130
    except Exception as error:
        store.set_status("failed", error=str(error)[:2000])
        write_perf_artifacts(store)
        raise

    validation = write_perf_artifacts(store)
    final = "completed" if validation["complete"] else "completed_with_missing"
    store.set_status(final, counts=counts)
    print(json.dumps({"counts": counts, "validation": {k: validation[k] for k in (
        "planned_trials", "completed_trials", "missing_trials", "load_failures", "valid", "complete")},
        "issues": validation["issues"][:20]}, indent=2))
    print(f"Derived outputs: {store.derived_dir}")
    return 0 if validation["valid"] else 4


def cmd_summarize(args: argparse.Namespace) -> int:
    from llmlab.analysis import write_perf_artifacts
    from llmlab.tracking import RunStore

    store = RunStore.open(Path(args.run_dir))
    validation = write_perf_artifacts(store)
    print(json.dumps({k: v for k, v in validation.items() if k != "missing_trial_keys"}, indent=2))
    return 0 if validation["valid"] else 4


def cmd_history_verify(_: argparse.Namespace) -> int:
    from llmlab.history import verify_checksums

    problems = verify_checksums()
    if problems:
        for line in problems:
            print("MISMATCH:", line)
        return 5
    print("All historical result files match recorded checksums.")
    return 0


# ---------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser."""
    parser = argparse.ArgumentParser(prog="llmlab", description=__doc__.split("\n")[0])
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("env").set_defaults(func=cmd_env)

    models = sub.add_parser("models").add_subparsers(dest="models_command", required=True)
    models.add_parser("list").set_defaults(func=cmd_models_list)
    check = models.add_parser("check")
    check.add_argument("key")
    check.add_argument("--precision", default="fp16", choices=["fp32", "fp16", "bf16"])
    check.add_argument("--quantization", default="none", choices=["none", "int8", "nf4", "nf4_double"])
    check.add_argument("--device", default="gpu", choices=["gpu", "cpu", "offload"])
    check.add_argument("--context", type=int, default=2048)
    check.add_argument("--batch", type=int, default=1)
    check.add_argument("--max-gpu-memory-mib", type=int, default=None)
    check.set_defaults(func=cmd_models_check)
    download = models.add_parser("download")
    download.add_argument("key")
    download.add_argument("--yes", action="store_true", help="actually download")
    download.add_argument("--min-free-gib", type=float, default=10.0)
    download.set_defaults(func=cmd_models_download)

    perf = sub.add_parser("perf").add_subparsers(dest="perf_command", required=True)
    run = perf.add_parser("run")
    run.add_argument("--config", required=True)
    run.add_argument("--resume", default=None, help="existing run directory")
    run.add_argument("--dry-run", action="store_true")
    run.add_argument(
        "--manual", action="append", metavar="KEY=VALUE",
        help="record a setting that cannot be detected (repeatable)",
    )
    run.set_defaults(func=cmd_perf_run)

    pre = sub.add_parser("preflight", help="capture and print the environment state")
    pre.add_argument("--manual", action="append", metavar="KEY=VALUE")
    pre.add_argument("--init-cuda", action="store_true", help="create a CUDA context first (enables PDH counters)")
    pre.set_defaults(func=cmd_preflight)

    summarize = sub.add_parser("summarize")
    summarize.add_argument("run_dir")
    summarize.set_defaults(func=cmd_summarize)

    history = sub.add_parser("history").add_subparsers(dest="history_command", required=True)
    history.add_parser("verify").set_defaults(func=cmd_history_verify)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(args.verbose)
    if args.func is cmd_perf_run and not getattr(args, "dry_run", False):
        from llmlab.benchlock import BenchmarkLockError, acquire

        try:
            lock = acquire("perf run")
        except BenchmarkLockError as error:
            print(f"ERROR: {error}", file=sys.stderr)
            return 7
        try:
            return int(args.func(args) or 0)
        finally:
            lock.release()
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
