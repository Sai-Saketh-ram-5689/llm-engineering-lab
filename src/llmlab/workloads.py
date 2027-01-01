"""Deterministic synthetic workloads for performance experiments.

Performance trials use exact-length token sequences built from a fixed
source passage, not chat-formatted prompts. This keeps input length an
exactly controlled variable across models and tokenizers. Token content does
not change the FLOPs of a dense decoder forward pass. Output length is
controlled separately with ``min_new_tokens``.

The source passage is the same one the historical context-scaling benchmark
used (``src/context_scaling_benchmark.py``), so the two sets of results stay
comparable.
"""

from __future__ import annotations

from typing import Any

SOURCE_TEXT = (
    "Artificial intelligence enables computers "
    "to learn patterns from data. Machine learning "
    "models use mathematical optimization to improve "
    "their predictions. Neural networks consist of "
    "multiple layers that transform representations. "
    "Transformer models use attention mechanisms "
    "to process sequential information. "
)


def synthetic_token_ids(tokenizer: Any, length: int) -> list[int]:
    """Exactly ``length`` token ids made by repeating :data:`SOURCE_TEXT`."""
    if length < 1:
        raise ValueError("length must be >= 1")
    source = tokenizer.encode(SOURCE_TEXT, add_special_tokens=False)
    if not source:
        raise ValueError("tokenizer produced no tokens for the source text")
    repeats = length // len(source) + 1
    return (source * repeats)[:length]


def synthetic_batch(tokenizer: Any, length: int, batch_size: int, device: str) -> dict[str, Any]:
    """Tensor inputs of shape ``(batch_size, length)`` with a full attention mask."""
    import torch

    ids = synthetic_token_ids(tokenizer, length)
    input_ids = torch.tensor([ids] * batch_size, dtype=torch.long, device=device)
    return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}
