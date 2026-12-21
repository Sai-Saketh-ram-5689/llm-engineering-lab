"""Machine-wide exclusive lock so only one benchmark process tree runs at a time.

Design
------
* The lock is an OS byte-range lock (``msvcrt.locking`` on Windows, ``fcntl.flock`` elsewhere) on
  ``results/.benchlock/benchmark.lock``. The operating system releases it when the owning process
  ends for any reason (normal exit, crash, ``taskkill``, power loss), so there are no stale locks
  to clean by hand.
* Owner details (pid, role, command, start time, token) are written to ``owner.json`` beside it
  for error messages. A leftover ``owner.json`` from a dead owner is informational only and is
  overwritten by the next owner.
* A runner (the sequence script) takes the lock and exports ``LLMLAB_BENCH_LOCK_TOKEN``. A child
  process is allowed to proceed without taking the lock only if the token matches ``owner.json``
  and the recorded owner pid is a live *ancestor* of the child. A copy of the token in an unrelated
  shell therefore does not bypass the lock.
"""

from __future__ import annotations

import json
import os
import secrets
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import psutil

ROOT = Path(__file__).resolve().parents[2]
LOCK_DIR = ROOT / "results" / ".benchlock"
TOKEN_ENV = "LLMLAB_BENCH_LOCK_TOKEN"


class BenchmarkLockError(RuntimeError):
    """Another benchmark is already active."""


def _lock_dir() -> Path:
    return Path(os.environ.get("LLMLAB_BENCH_LOCK_DIR", LOCK_DIR))


def _try_lock(fd: int) -> bool:
    try:
        if sys.platform == "win32":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _unlock(fd: int) -> None:
    try:
        if sys.platform == "win32":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass


def read_owner(directory: Path | None = None) -> dict | None:
    try:
        return json.loads(((directory or _lock_dir()) / "owner.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _is_ancestor(pid: int) -> bool:
    try:
        return any(p.pid == pid for p in psutil.Process().parents())
    except psutil.Error:
        return False


def _describe(owner: dict | None) -> str:
    if not owner:
        return "owner details unavailable"
    alive = psutil.pid_exists(int(owner.get("pid", -1)))
    return (f"pid {owner.get('pid')} ({'running' if alive else 'not found'}), role '{owner.get('role')}', "
            f"started {owner.get('started')}, command: {owner.get('command')}")


class BenchLock:
    """Handle returned by :func:`acquire`; call :meth:`release` (or use the context manager)."""

    def __init__(self, fd: int | None, directory: Path, token: str | None, inherited: bool):
        self.fd, self.directory, self.token, self.inherited = fd, directory, token, inherited

    def release(self) -> None:
        if self.inherited or self.fd is None:
            return
        owner = read_owner(self.directory)
        if owner and owner.get("pid") == os.getpid():
            try:
                (self.directory / "owner.json").unlink()
            except OSError:
                pass
        _unlock(self.fd)
        os.close(self.fd)
        self.fd = None
        if os.environ.get(TOKEN_ENV) == self.token:
            os.environ.pop(TOKEN_ENV, None)


def acquire(role: str, *, allow_inherited: bool = True) -> BenchLock:
    """Take the benchmark lock, or raise :class:`BenchmarkLockError` with the active owner's details."""
    directory = _lock_dir()
    directory.mkdir(parents=True, exist_ok=True)
    token = os.environ.get(TOKEN_ENV)
    if allow_inherited and token:
        owner = read_owner(directory)
        if (owner and owner.get("token") == token and psutil.pid_exists(int(owner["pid"]))
                and _is_ancestor(int(owner["pid"]))):
            return BenchLock(None, directory, token, inherited=True)
    fd = os.open(str(directory / "benchmark.lock"), os.O_RDWR | os.O_CREAT)
    if not _try_lock(fd):
        os.close(fd)
        raise BenchmarkLockError(
            "Another benchmark is already active; refusing to start a second one. "
            + _describe(read_owner(directory))
        )
    token = secrets.token_hex(8)
    info = {"pid": os.getpid(), "role": role, "token": token, "command": " ".join(sys.argv)[:300],
            "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    tmp = directory / f"owner.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(info), encoding="utf-8")
    os.replace(tmp, directory / "owner.json")
    os.environ[TOKEN_ENV] = token
    return BenchLock(fd, directory, token, inherited=False)


@contextmanager
def benchmark_lock(role: str) -> Iterator[BenchLock]:
    lock = acquire(role)
    try:
        yield lock
    finally:
        lock.release()
