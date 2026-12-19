"""LLM Engineering Lab research framework.

The ``llmlab`` package is the reusable, configuration-driven layer of the
repository. The legacy single-purpose scripts in ``src/*.py`` and
``evaluation/*.py`` remain untouched and continue to work; ``llmlab`` adds a
model registry, hardware detection, memory estimation, telemetry, statistics
and append-only experiment tracking on top of the same measurement approach.
"""

__version__ = "0.2.0"
