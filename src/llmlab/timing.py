"""Generation timing: TTFT, prefill, decode, inter-token latency.

Definitions (all wall-clock, ``time.perf_counter``):

* ``t_start``: immediately before ``model.generate`` after a device sync.
* token timestamps: taken in ``Streamer.put``. Hugging Face calls
  ``streamer.put(next_tokens.cpu())``. The ``.cpu()`` copy blocks until the
  token exists on the host, so each timestamp is implicitly device-synchronised.
  (Verified for transformers 4.57, ``generation/utils.py``.)
* ``t_end``: after ``generate`` returns and a final device sync.

Derived metrics:

* TTFT = first token timestamp - t_start. Covers prefill + first sampling
  step + device-to-host copy. Used as the prefill latency.
* decode time = last token timestamp - first token timestamp.
* TPOT = decode time / (n_output - 1).
* ITL = differences between consecutive token timestamps.
* E2E = t_end - t_start.
"""

from __future__ import annotations

import time
from typing import Any


class TimingStreamer:
    """Records a timestamp each time a new token step is produced.

    Implements the duck-typed streamer interface (``put``/``end``) used by
    ``GenerationMixin.generate``. It does not subclass ``BaseStreamer``, so
    this module imports without transformers (CPU-only CI).
    """

    def __init__(self) -> None:
        self.timestamps: list[float] = []
        self._prompt_seen = False

    def put(self, value: Any) -> None:  # noqa: D401 - HF interface
        if not self._prompt_seen:
            self._prompt_seen = True  # first call carries the prompt ids
            return
        self.timestamps.append(time.perf_counter())

    def end(self) -> None:
        """No-op; required by the streamer interface."""


def token_metrics(
    t_start: float,
    t_end: float,
    timestamps: list[float],
    input_tokens: int,
    batch_size: int = 1,
) -> dict[str, Any]:
    """Compute latency/throughput metrics from raw timestamps (pure function)."""
    n = len(timestamps)
    e2e = t_end - t_start
    result: dict[str, Any] = {
        "output_tokens_per_sequence": n,
        "e2e_ms": e2e * 1000.0,
        "ttft_ms": None,
        "decode_ms": None,
        "tpot_ms": None,
        "prefill_tokens_per_s": None,
        "decode_tokens_per_s": None,
        "e2e_output_tokens_per_s": (n * batch_size / e2e) if e2e > 0 else None,
        "itl_ms": [],
    }
    if n == 0:
        return result
    ttft = timestamps[0] - t_start
    result["ttft_ms"] = ttft * 1000.0
    if ttft > 0:
        result["prefill_tokens_per_s"] = input_tokens * batch_size / ttft
    if n > 1:
        decode = timestamps[-1] - timestamps[0]
        result["decode_ms"] = decode * 1000.0
        result["tpot_ms"] = decode / (n - 1) * 1000.0
        if decode > 0:
            result["decode_tokens_per_s"] = (n - 1) * batch_size / decode
        result["itl_ms"] = [
            (b - a) * 1000.0 for a, b in zip(timestamps[:-1], timestamps[1:])
        ]
    return result
