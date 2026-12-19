"""Model registry backed by ``configs/models.yaml``.

The registry is the single source of truth for which models the lab knows
about, the exact revision to load, and the architecture fields used for
memory estimation. It never downloads anything.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from llmlab.paths import MODEL_REGISTRY

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
VALID_STATUSES = {"cached", "candidate", "gated", "offload_only"}


@dataclass(frozen=True)
class ModelSpec:
    """Static description of one model at one pinned revision."""

    key: str
    repo_id: str
    revision: str
    family: str
    license: str
    gated: bool
    status: str
    parameters: int
    architecture: str
    num_hidden_layers: int | None = None
    num_attention_heads: int | None = None
    num_key_value_heads: int | None = None
    head_dim: int | None = None
    hidden_size: int | None = None
    vocab_size: int | None = None
    tie_word_embeddings: bool | None = None
    max_position_embeddings: int | None = None
    generation_config: dict[str, Any] = field(default_factory=dict)
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    @property
    def architecture_known(self) -> bool:
        """True when every field needed for memory estimation is present."""
        return None not in (
            self.num_hidden_layers,
            self.num_key_value_heads,
            self.head_dim,
            self.hidden_size,
            self.vocab_size,
            self.tie_word_embeddings,
        )

    def embedding_parameters(self) -> int | None:
        """Parameters in input embedding plus untied LM head.

        bitsandbytes keeps these modules in the compute dtype, so they are
        not reduced by INT8/NF4 quantization.
        """
        if self.vocab_size is None or self.hidden_size is None:
            return None
        per_matrix = self.vocab_size * self.hidden_size
        return per_matrix if self.tie_word_embeddings else 2 * per_matrix

    def kv_bytes_per_token(self, bytes_per_element: float = 2.0) -> float | None:
        """KV-cache bytes per token (keys + values across all layers)."""
        if not self.architecture_known:
            return None
        return (
            2
            * self.num_hidden_layers
            * self.num_key_value_heads
            * self.head_dim
            * bytes_per_element
        )


class RegistryError(ValueError):
    """Raised when the registry file is malformed."""


def load_registry(path: Path = MODEL_REGISTRY) -> dict[str, ModelSpec]:
    """Parse and validate the registry, returning specs keyed by short name."""
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict) or "models" not in raw:
        raise RegistryError(f"{path} has no 'models' mapping")

    specs: dict[str, ModelSpec] = {}
    for key, entry in raw["models"].items():
        try:
            spec = ModelSpec(key=key, **entry)
        except TypeError as error:
            raise RegistryError(f"{key}: {error}") from error
        validate_spec(spec)
        specs[key] = spec
    return specs


def validate_spec(spec: ModelSpec) -> None:
    """Static consistency checks. Raises :class:`RegistryError` on failure."""
    if not _SHA_RE.match(spec.revision):
        raise RegistryError(f"{spec.key}: revision must be a 40-char commit SHA")
    if "/" not in spec.repo_id:
        raise RegistryError(f"{spec.key}: repo_id must be 'org/name'")
    if spec.status not in VALID_STATUSES:
        raise RegistryError(f"{spec.key}: unknown status {spec.status!r}")
    if spec.gated and spec.status not in {"gated", "cached"}:
        raise RegistryError(f"{spec.key}: gated model must have status 'gated' or 'cached'")
    if spec.parameters <= 0:
        raise RegistryError(f"{spec.key}: parameters must be positive")


def get_model(key: str, path: Path = MODEL_REGISTRY) -> ModelSpec:
    """Look up one model by registry key."""
    registry = load_registry(path)
    if key not in registry:
        raise KeyError(f"Unknown model {key!r}. Known: {sorted(registry)}")
    return registry[key]


def local_snapshot(spec: ModelSpec) -> Path | None:
    """Return the local HF-cache snapshot directory for the pinned revision.

    Returns ``None`` when the pinned revision is not fully cached. Does not
    touch the network.
    """
    try:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError
    except ImportError:
        return None
    try:
        path = snapshot_download(
            spec.repo_id,
            revision=spec.revision,
            local_files_only=True,
        )
    except (LocalEntryNotFoundError, FileNotFoundError, OSError):
        return None
    snapshot = Path(path)
    has_weights = any(snapshot.glob("*.safetensors")) or any(snapshot.glob("*.bin"))
    return snapshot if has_weights else None


def snapshot_size_bytes(snapshot: Path) -> int:
    """Size of the resolved files in a snapshot (follows HF cache symlinks)."""
    total = 0
    for item in snapshot.iterdir():
        try:
            total += item.resolve().stat().st_size
        except OSError:
            continue
    return total
