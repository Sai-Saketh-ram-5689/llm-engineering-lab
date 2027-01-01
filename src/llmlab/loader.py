"""Model loading, placement, quantization and unloading.

Loading is offline-only by default (``local_files_only=True``) at the pinned
registry revision, so an experiment can never silently download weights or
pick up a different revision than the one recorded in its manifest.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

from llmlab.memory import MIB, cuda_cleanup
from llmlab.registry import ModelSpec

VALID_PRECISIONS = ("fp32", "fp16", "bf16")
VALID_QUANTIZATIONS = ("none", "int8", "nf4", "nf4_double")
VALID_DEVICES = ("gpu", "cpu", "offload")


@dataclass(frozen=True)
class LoadConfig:
    """How to load a model: dtype, quantization and placement."""

    precision: str = "fp16"
    quantization: str = "none"
    device: str = "gpu"
    attn_implementation: str | None = "sdpa"
    max_gpu_memory_mib: int | None = None  # offload only
    max_cpu_memory_gib: int | None = None  # offload only
    # SDPA backend preference applied around generate (None = torch default).
    # "cudnn" puts cuDNN attention first, then efficient, then math. See
    # docs/phase2d_attention_memory.md for why this matters on this machine.
    sdpa_backend: str | None = None

    def validate(self) -> None:
        """Raise ``ValueError`` for combinations this lab does not support."""
        if self.precision not in VALID_PRECISIONS:
            raise ValueError(f"precision must be one of {VALID_PRECISIONS}")
        if self.quantization not in VALID_QUANTIZATIONS:
            raise ValueError(f"quantization must be one of {VALID_QUANTIZATIONS}")
        if self.device not in VALID_DEVICES:
            raise ValueError(f"device must be one of {VALID_DEVICES}")
        if self.quantization != "none" and self.device == "cpu":
            raise ValueError("bitsandbytes quantization is only supported on GPU here")
        if self.quantization != "none" and self.precision == "fp32":
            raise ValueError("use fp16 or bf16 as the compute dtype for quantized models")
        if self.device == "offload" and self.max_gpu_memory_mib is None:
            raise ValueError("offload requires max_gpu_memory_mib")
        if self.sdpa_backend not in (None, "cudnn", "efficient", "math"):
            raise ValueError("sdpa_backend must be one of None, cudnn, efficient, math")
        if self.sdpa_backend is not None and self.attn_implementation != "sdpa":
            raise ValueError("sdpa_backend requires attn_implementation='sdpa'")

    @property
    def label(self) -> str:
        """Short, filesystem-safe identifier, e.g. ``gpu-fp16-nf4-sdpa``."""
        parts = [self.device, self.precision, self.quantization, self.attn_implementation or "default"]
        if self.sdpa_backend:
            parts.append(self.sdpa_backend)
        return "-".join(parts)

    def sdpa_context(self):
        """Context manager that applies ``sdpa_backend`` (no-op when unset)."""
        import contextlib

        if not self.sdpa_backend:
            return contextlib.nullcontext()
        from torch.nn.attention import SDPBackend, sdpa_kernel

        order = {
            "cudnn": [SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH],
            "efficient": [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH],
            "math": [SDPBackend.MATH],
        }[self.sdpa_backend]
        return sdpa_kernel(order, set_priority=True)


@dataclass
class LoadedModel:
    """A loaded tokenizer/model pair plus measured load metadata."""

    spec: ModelSpec
    config: LoadConfig
    tokenizer: Any
    model: Any
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def input_device(self) -> str:
        """Device that input tensors must be placed on."""
        return "cpu" if self.config.device == "cpu" else "cuda:0"


def _torch_dtype(precision: str) -> Any:
    import torch

    return {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]


def _quantization_config(cfg: LoadConfig) -> Any:
    if cfg.quantization == "none":
        return None
    from transformers import BitsAndBytesConfig

    if cfg.quantization == "int8":
        return BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_threshold=6.0,
            llm_int8_enable_fp32_cpu_offload=cfg.device == "offload",
        )
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=_torch_dtype(cfg.precision),
        bnb_4bit_use_double_quant=cfg.quantization == "nf4_double",
        llm_int8_enable_fp32_cpu_offload=cfg.device == "offload",
    )


def _device_map(cfg: LoadConfig) -> tuple[Any, dict[str, Any] | None]:
    if cfg.device == "gpu":
        return {"": 0}, None
    if cfg.device == "cpu":
        return {"": "cpu"}, None
    max_memory: dict[Any, str] = {0: f"{cfg.max_gpu_memory_mib}MiB"}
    if cfg.max_cpu_memory_gib is not None:
        max_memory["cpu"] = f"{cfg.max_cpu_memory_gib}GiB"
    return "auto", max_memory


def check_compatibility(spec: ModelSpec, cfg: LoadConfig) -> list[str]:
    """Return blocking problems for loading ``spec`` with ``cfg`` on this host."""
    problems: list[str] = []
    try:
        cfg.validate()
    except ValueError as error:
        problems.append(str(error))
    if spec.gated and spec.status != "cached":
        problems.append("gated model: accept the license and authenticate before use")
    try:
        import torch
    except ImportError:
        problems.append("PyTorch is not installed")
        return problems
    if cfg.device in {"gpu", "offload"} and not torch.cuda.is_available():
        problems.append("CUDA is not available")
    if (
        cfg.precision == "bf16"
        and cfg.device != "cpu"
        and torch.cuda.is_available()
        and not torch.cuda.is_bf16_supported()
    ):
        problems.append("GPU does not support bf16")
    return problems


def load_model(
    spec: ModelSpec,
    cfg: LoadConfig,
    local_files_only: bool = True,
) -> LoadedModel:
    """Load ``spec`` at its pinned revision according to ``cfg``.

    Load time covers ``from_pretrained`` through device synchronisation. It
    depends on the OS file cache, so the first load after boot is slower than
    later loads. ``metadata['load_index_in_process']`` records the order.
    """
    import psutil
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    problems = check_compatibility(spec, cfg)
    if problems:
        raise RuntimeError(f"Incompatible configuration for {spec.key}: {problems}")

    cuda_cleanup()
    use_cuda = cfg.device != "cpu"
    # Gated models need the user's cached login; others are loaded anonymously.
    token: Any = None if spec.gated else False

    tokenizer = AutoTokenizer.from_pretrained(
        spec.repo_id,
        revision=spec.revision,
        local_files_only=local_files_only,
        token=token,
    )

    device_map, max_memory = _device_map(cfg)
    kwargs: dict[str, Any] = {
        "revision": spec.revision,
        "dtype": _torch_dtype(cfg.precision),
        "device_map": device_map,
        "local_files_only": local_files_only,
        "token": token,
        "low_cpu_mem_usage": True,
    }
    if max_memory is not None:
        kwargs["max_memory"] = max_memory
    if cfg.attn_implementation:
        kwargs["attn_implementation"] = cfg.attn_implementation
    quant = _quantization_config(cfg)
    if quant is not None:
        kwargs["quantization_config"] = quant

    process = psutil.Process()
    rss_before = process.memory_info().rss
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(spec.repo_id, **kwargs)
    model.eval()
    if use_cuda:
        torch.cuda.synchronize()
    load_time = time.perf_counter() - start

    metadata: dict[str, Any] = {
        "load_time_s": load_time,
        "rss_before_load_mib": rss_before / MIB,
        "rss_after_load_mib": process.memory_info().rss / MIB,
        "attn_implementation_actual": getattr(model.config, "_attn_implementation", None),
        "param_dtype_actual": str(next(model.parameters()).dtype),
        "footprint_mib": model.get_memory_footprint() / MIB,
        "num_parameters_loaded": sum(p.numel() for p in model.parameters()),
    }
    if use_cuda:
        metadata.update(
            {
                "model_allocated_mib": torch.cuda.memory_allocated() / MIB,
                "model_reserved_mib": torch.cuda.memory_reserved() / MIB,
                "loading_peak_allocated_mib": torch.cuda.max_memory_allocated() / MIB,
            }
        )
    hf_map = getattr(model, "hf_device_map", None)
    if hf_map:
        placement: dict[str, int] = {}
        for device in hf_map.values():
            placement[str(device)] = placement.get(str(device), 0) + 1
        metadata["device_placement_module_counts"] = placement

    if cfg.quantization != "none":
        import bitsandbytes as bnb

        int8_layers = sum(isinstance(m, bnb.nn.Linear8bitLt) for m in model.modules())
        int4_layers = sum(isinstance(m, bnb.nn.Linear4bit) for m in model.modules())
        metadata.update({"int8_layers": int8_layers, "int4_layers": int4_layers})
        expected = int8_layers if cfg.quantization == "int8" else int4_layers
        if expected == 0:
            raise RuntimeError(f"No {cfg.quantization} layers found after loading")

    # Neutralise sampling defaults from generation_config.json; experiments
    # pass decoding parameters explicitly so the recorded config is complete.
    gen = model.generation_config
    metadata["vendor_generation_config"] = {
        k: getattr(gen, k, None) for k in ("do_sample", "temperature", "top_p", "top_k")
    }
    gen.do_sample = False
    gen.temperature = None
    gen.top_p = None
    gen.top_k = None
    if hasattr(gen, "repetition_penalty"):
        gen.repetition_penalty = None

    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    return LoadedModel(spec=spec, config=cfg, tokenizer=tokenizer, model=model, metadata=metadata)


def unload(loaded: LoadedModel | None) -> None:
    """Drop model references and release GPU memory."""
    if loaded is None:
        return
    loaded.model = None
    loaded.tokenizer = None
    cuda_cleanup()


def format_chat(loaded: LoadedModel, messages: list[dict[str, str]]) -> str:
    """Render ``messages`` with the model's own chat template.

    Model-specific template switches from the registry (for example Qwen3
    ``enable_thinking``) are applied. Raises when the tokenizer has no chat
    template instead of guessing a format.
    """
    tokenizer = loaded.tokenizer
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError(f"{loaded.spec.key} tokenizer has no chat template")
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        **loaded.spec.chat_template_kwargs,
    )


def config_dict(cfg: LoadConfig) -> dict[str, Any]:
    """Serializable form of a load configuration."""
    return asdict(cfg)
