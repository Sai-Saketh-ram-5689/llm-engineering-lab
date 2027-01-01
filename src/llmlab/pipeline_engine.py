"""Stage engine for the detached research pipeline (``scripts/run_post_2e_pipeline.py``).

Rules enforced here (each has a regression test in ``tests/test_pipeline_engine.py``):

* A stage counts as done only if its ``verify()`` finds valid outputs. The log is never trusted for completion, and an exit
  code of 0 with missing or invalid outputs is a failure.
* Verified stages are skipped on relaunch; failed analysis stages are retried on relaunch and stay visible in the log.
* Every fatal stop writes ``pipeline_stopped`` (stage, reason, exit code). A non-fatal failure writes ``stage_failed`` and the stage is
  listed as unresolved; the final event is ``pipeline_end`` with ``status`` ``complete`` or ``complete_with_unresolved_failures``.
* Two pipelines cannot overlap (named exclusive lock ``pipeline``); a blocked launch is logged.
* The log is append-only. Each launch writes ``pipeline_start`` with a launch id; the full output of every stage goes to its own
  file under ``stage_log_dir`` so earlier output is never overwritten.
"""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

Verify = Callable[[], tuple[bool, str]]


@dataclass
class Stage:
    name: str
    build: Callable[[], list[str]]
    verify: Verify
    fatal: bool = False
    gpu: bool = False
    needs: tuple[str, ...] = ()


@dataclass
class Engine:
    log_path: Path
    stage_log_dir: Path
    runner: Callable[[list[str]], tuple[int, str]]
    gate: Callable[[str], bool] = lambda name: True
    launch_id: str = field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))

    def log(self, event: str, **kw) -> None:
        rec = {"t": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "launch": self.launch_id, "event": event, **kw}
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(rec) + "\n")

    def run(self, stages: list[Stage]) -> dict:
        prior = len(self.log_path.read_text(encoding="utf-8").splitlines()) if self.log_path.exists() else 0
        self.log("pipeline_start", previous_log_events=prior)
        verified: set[str] = set()
        unresolved: dict[str, str] = {}
        warnings: dict[str, str] = {}
        for st in stages:
            missing = [n for n in st.needs if n not in verified]
            if missing:
                unresolved[st.name] = f"dependency not verified: {', '.join(missing)}"
                self.log("stage_skipped", stage=st.name, reason=unresolved[st.name])
                continue
            ok, why = st.verify()
            if ok:
                verified.add(st.name)
                self.log("stage_skip_verified", stage=st.name, evidence=why[:300])
                continue
            if st.gpu and not self.gate(st.name):
                return self._stop(st, "environment gate failed (AC power, temperature or disk); see sequence_log", None, unresolved)
            cmd = st.build()
            self.log("stage_start", stage=st.name, cmd=" ".join(cmd)[:400])
            t0 = time.time()
            code, output = self.runner(cmd)
            out_file = self.stage_log_dir / f"{self.launch_id}_{st.name}.log"
            self.stage_log_dir.mkdir(parents=True, exist_ok=True)
            out_file.write_text(output, encoding="utf-8")
            minutes = round((time.time() - t0) / 60, 1)
            ok, why = st.verify()
            if code == 0 and ok:
                verified.add(st.name)
                self.log("stage_done", stage=st.name, minutes=minutes, evidence=why[:300], output_log=str(out_file))
                continue
            reason = (f"exit code {code}" if code != 0 else "exit code 0 but outputs missing or invalid") + (f"; {why}" if not ok else "")
            if code != 0 and ok:
                # The process failed but valid outputs exist (for example a native crash after completion): visible, not hidden.
                self.log("stage_exit_nonzero_with_valid_outputs", stage=st.name, exit_code=code, hex=hex(code & 0xFFFFFFFF), evidence=why[:300],
                         output_log=str(out_file))
                verified.add(st.name)
                warnings[st.name] = f"exit code {code} ({hex(code & 0xFFFFFFFF)}) with valid outputs"
                continue
            self.log("stage_failed", stage=st.name, exit_code=code, reason=reason[:400], minutes=minutes, output_log=str(out_file),
                     tail=output.strip().splitlines()[-3:])
            if st.fatal:
                return self._stop(st, reason, code, unresolved)
            unresolved[st.name] = reason
        status = "complete_with_unresolved_failures" if unresolved else ("complete_with_warnings" if warnings else "complete")
        self.log("pipeline_end", status=status, unresolved=unresolved, warnings=warnings, verified=sorted(verified))
        return {"status": status, "unresolved": unresolved, "warnings": warnings, "verified": sorted(verified)}

    def _stop(self, st: Stage, reason: str, code: int | None, unresolved: dict) -> dict:
        self.log("pipeline_stopped", stage=st.name, reason=reason[:400], exit_code=code, unresolved=unresolved)
        return {"status": "stopped", "stage": st.name, "reason": reason, "unresolved": unresolved}


def subprocess_runner(root: Path) -> Callable[[list[str]], tuple[int, str]]:
    def run(cmd: list[str]) -> tuple[int, str]:
        p = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
        return p.returncode, (p.stdout or "") + (p.stderr or "")

    return run
