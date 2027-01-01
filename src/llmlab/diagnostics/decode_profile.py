"""Phase 2B diagnostic profiling (pre-registered in docs/protocols/phase2b_batch_scaling.md §9).

Runs separately from the throughput sessions; profiled timings are never
used as latency estimates.

P1  device-to-device copy bandwidth -> lower bound for a decode step
P2  kernel launch cost: eager tiny kernels vs CUDA-graph replay
P3  torch.profiler over generate: CUDA kernel time and kernel count per decode
    step, compared with unprofiled TPOT (H-B4: kernel time < 50% of step time)
P4  generate with vs without the timing streamer (per-token D2H copy cost)
P5  (exploratory addition, motivated by Phase 2D) default SDPA vs cuDNN SDPA TPOT

Usage::

    uv run python -m llmlab.diagnostics.decode_profile --out results/diagnostics/phase2b_profile_<stamp>
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

MIB = 2**20


def _sync():
    import torch

    torch.cuda.synchronize()


def p1_bandwidth(size_mib: int = 256, reps: int = 50) -> dict[str, Any]:
    import torch

    x = torch.empty(size_mib * MIB, dtype=torch.uint8, device="cuda")
    y = torch.empty_like(x)
    for _ in range(5):
        y.copy_(x)
    _sync()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        y.copy_(x)
        _sync()
        times.append(time.perf_counter() - t0)
    del x, y
    med = statistics.median(times)
    # A copy reads and writes every byte.
    return {"size_mib": size_mib, "reps": reps, "median_s": med,
            "effective_gb_per_s": 2 * size_mib * MIB / med / 1e9,
            "best_gb_per_s": 2 * size_mib * MIB / min(times) / 1e9}


def p2_launch(n: int = 10000) -> dict[str, Any]:
    import torch

    a = torch.zeros(1, device="cuda")
    for _ in range(100):
        a.add_(1)
    _sync()
    t0 = time.perf_counter()
    for _ in range(n):
        a.add_(1)
    t_issue = time.perf_counter() - t0
    _sync()
    t_eager = time.perf_counter() - t0

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        a.add_(1)
    torch.cuda.current_stream().wait_stream(stream)
    with torch.cuda.graph(graph):
        for _ in range(n):
            a.add_(1)
    graph.replay()
    _sync()
    t0 = time.perf_counter()
    graph.replay()
    _sync()
    t_graph = time.perf_counter() - t0
    return {"kernels": n, "eager_issue_us_per_kernel": t_issue / n * 1e6,
            "eager_total_us_per_kernel": t_eager / n * 1e6,
            "graph_replay_us_per_kernel": t_graph / n * 1e6}


def _generate(loaded, batch, new_tokens: int, streamer=None, ctx=None):
    import contextlib

    import torch

    kwargs = {"max_new_tokens": new_tokens, "min_new_tokens": new_tokens, "do_sample": False,
              "pad_token_id": loaded.tokenizer.pad_token_id}
    if streamer is not None:
        kwargs["streamer"] = streamer
    with torch.inference_mode(), (ctx or contextlib.nullcontext()):
        return loaded.model.generate(**batch, **kwargs)


def _profile_kernels(fn) -> dict[str, Any]:
    import torch
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn()
        _sync()
    kernel_us, kernels, cpu_op_us = 0.0, 0, 0.0
    for evt in prof.events():
        dt = str(getattr(evt, "device_type", ""))
        if "CUDA" in dt:
            kernel_us += evt.device_time if hasattr(evt, "device_time") else evt.cuda_time
            kernels += 1
    for avg in prof.key_averages():
        if avg.key.startswith("aten::"):
            cpu_op_us += avg.self_cpu_time_total
    return {"kernel_time_ms": kernel_us / 1000, "kernel_count": kernels, "aten_self_cpu_ms": cpu_op_us / 1000}


def p3_profile(loaded, input_tokens: int, batch_size: int, new_tokens: int = 32, reps: int = 5) -> dict[str, Any]:
    from llmlab.timing import TimingStreamer, token_metrics
    from llmlab.workloads import synthetic_batch

    batch = synthetic_batch(loaded.tokenizer, input_tokens, batch_size, loaded.input_device)
    for _ in range(2):
        _generate(loaded, batch, new_tokens)
    tpots = []
    for _ in range(reps):
        streamer = TimingStreamer()
        _sync()
        t0 = time.perf_counter()
        _generate(loaded, batch, new_tokens, streamer)
        _sync()
        t1 = time.perf_counter()
        tpots.append(token_metrics(t0, t1, streamer.timestamps, input_tokens, batch_size)["tpot_ms"])
    short = _profile_kernels(lambda: _generate(loaded, batch, 1))
    long = _profile_kernels(lambda: _generate(loaded, batch, new_tokens + 1))
    steps = new_tokens
    per_step_kernel_ms = (long["kernel_time_ms"] - short["kernel_time_ms"]) / steps
    tpot = statistics.median(tpots)
    return {
        "input_tokens": input_tokens, "batch_size": batch_size, "decode_steps": steps,
        "unprofiled_tpot_ms_median": tpot, "unprofiled_tpot_ms": tpots,
        "kernel_ms_per_decode_step": per_step_kernel_ms,
        "kernels_per_decode_step": (long["kernel_count"] - short["kernel_count"]) / steps,
        "aten_self_cpu_ms_per_decode_step_profiled": (long["aten_self_cpu_ms"] - short["aten_self_cpu_ms"]) / steps,
        "gpu_kernel_fraction_of_step": per_step_kernel_ms / tpot if tpot else None,
        "profiles": {"prefill_plus_1": short, f"prefill_plus_{new_tokens + 1}": long},
    }


def _alternating(loaded, batch, new_tokens: int, a, b, pairs: int) -> dict[str, Any]:
    """Alternate two generate variants; returns E2E ms lists and paired stats."""
    from llmlab.stats import paired_permutation_test

    ea, eb = [], []
    for i in range(pairs):
        order = (a, b) if i % 2 == 0 else (b, a)
        for fn in order:
            _sync()
            t0 = time.perf_counter()
            fn()
            _sync()
            (ea if fn is a else eb).append((time.perf_counter() - t0) * 1000)
    diffs = [x - y for x, y in zip(ea, eb)]
    return {"a_ms": ea, "b_ms": eb, "median_a_ms": statistics.median(ea), "median_b_ms": statistics.median(eb),
            "median_paired_diff_ms": statistics.median(diffs),
            "per_token_diff_ms": statistics.median(diffs) / new_tokens,
            "permutation_p": paired_permutation_test(ea, eb)}


def p4_streamer(loaded, new_tokens: int = 64, pairs: int = 10) -> dict[str, Any]:
    from llmlab.timing import TimingStreamer
    from llmlab.workloads import synthetic_batch

    batch = synthetic_batch(loaded.tokenizer, 128, 1, loaded.input_device)
    _generate(loaded, batch, 8)
    res = _alternating(loaded, batch, new_tokens,
                       lambda: _generate(loaded, batch, new_tokens, TimingStreamer()),
                       lambda: _generate(loaded, batch, new_tokens), pairs)
    res["a"], res["b"] = "with streamer", "without streamer"
    return res


def p5_cudnn_decode(loaded, new_tokens: int = 64, pairs: int = 10) -> dict[str, Any]:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from llmlab.workloads import synthetic_batch

    out = {}
    for L in (128, 2048):
        batch = synthetic_batch(loaded.tokenizer, L, 1, loaded.input_device)
        cudnn = lambda: sdpa_kernel(  # noqa: E731
            [SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH], set_priority=True)
        _generate(loaded, batch, 8)
        _generate(loaded, batch, 8, ctx=cudnn())
        res = _alternating(loaded, batch, new_tokens,
                           lambda: _generate(loaded, batch, new_tokens),
                           lambda: _generate(loaded, batch, new_tokens, ctx=cudnn()), pairs)
        res["a"], res["b"] = "default SDPA", "cuDNN-first SDPA"
        out[f"L={L}"] = res
    return out


def main(argv: list[str] | None = None) -> int:
    from llmlab.benchlock import benchmark_lock

    with benchmark_lock("decode_profile"):
        return _main(argv)


def _main(argv: list[str] | None = None) -> int:
    import torch

    from llmlab.env import environment_snapshot
    from llmlab.loader import LoadConfig, load_model, unload
    from llmlab.memory import cuda_cleanup
    from llmlab.preflight import capture
    from llmlab.registry import get_model

    parser = argparse.ArgumentParser(description="Phase 2B diagnostic profiling")
    parser.add_argument("--out", required=True)
    parser.add_argument("--allow-battery", action="store_true", help="run even if not on AC (results flagged)")
    args = parser.parse_args(argv)
    torch.empty(1, device="cuda")
    pre = capture()
    on_ac = (pre["values"].get("power_source") or {}).get("ac_power")
    if on_ac is False and not args.allow_battery:
        print("Not on AC power; timing diagnostics would not be comparable. Use --allow-battery to override.")
        return 6
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    result: dict[str, Any] = {"kind": "diagnostic", "protocol": "docs/protocols/phase2b_batch_scaling.md#9",
                              "environment": environment_snapshot(), "preflight": pre}

    def save():
        (out / "decode_profile.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")

    result["P1_bandwidth"] = p1_bandwidth()
    result["P2_launch"] = p2_launch()
    save()
    print(json.dumps({k: result[k] for k in ("P1_bandwidth", "P2_launch")}, indent=1))
    spec = get_model("qwen2.5-0.5b-instruct")
    result["P3"] = []
    for quant in ("none", "nf4"):
        loaded = load_model(spec, LoadConfig(precision="fp16", quantization=quant))
        try:
            result.setdefault("weights_mib", {})[quant] = loaded.metadata.get("model_allocated_mib")
            for b in (1, 8, 32):
                rec = {"model": spec.key, "quantization": quant, **p3_profile(loaded, 128, b)}
                result["P3"].append(rec)
                print(f"P3 {quant} B={b}: TPOT {rec['unprofiled_tpot_ms_median']:.1f} ms, kernel/step "
                      f"{rec['kernel_ms_per_decode_step']:.2f} ms ({rec['gpu_kernel_fraction_of_step']:.1%}), "
                      f"{rec['kernels_per_decode_step']:.0f} kernels/step")
                save()
            if quant == "none":
                result["P4_streamer"] = p4_streamer(loaded)
                result["P5_cudnn_decode"] = p5_cudnn_decode(loaded)
                save()
                print("P4", {k: result["P4_streamer"][k] for k in ("median_paired_diff_ms", "permutation_p")})
                for k, v in result["P5_cudnn_decode"].items():
                    print("P5", k, {x: v[x] for x in ("median_a_ms", "median_b_ms", "per_token_diff_ms", "permutation_p")})
        finally:
            unload(loaded)
            cuda_cleanup()
    result["finished_preflight"] = capture()
    save()
    print(f"wrote {out / 'decode_profile.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
