"""Read-only Windows host probes: per-core effective frequency and utility, user idle time and foreground process.

* Per logical processor (PDH ``\\Processor Information(*)``):
  * ``Processor Frequency`` (nominal MHz);
  * ``% Processor Performance`` (actual relative to nominal; can exceed 100 under turbo);
  * ``% Processor Utility`` and ``% Processor Time``.

  Effective MHz = nominal × performance / 100. The rate counters need two collections, so the
  first :meth:`PdhCpu.read` primes them and returns ``None``.
* :func:`user_idle_seconds`: seconds since the last keyboard or mouse input (``GetLastInputInfo``).
  Agent tool activity is not user input.
* :func:`foreground_process`: PID and executable name of the foreground window's process.

Nothing here changes any setting. Every function returns ``None`` when unavailable.
"""

from __future__ import annotations

import ctypes
import sys
from typing import Any

PDH_FMT_DOUBLE = 0x00000200
PDH_MORE_DATA = 0x800007D2


class _FmtValueD(ctypes.Structure):
    _fields_ = [("CStatus", ctypes.c_uint32), ("pad", ctypes.c_uint32), ("doubleValue", ctypes.c_double)]


class _FmtItemD(ctypes.Structure):
    _fields_ = [("szName", ctypes.c_wchar_p), ("FmtValue", _FmtValueD)]


class PdhCpu:
    COUNTERS = {
        "nominal_mhz": r"\Processor Information(*)\Processor Frequency",
        "performance_pct": r"\Processor Information(*)\% Processor Performance",
        "utility_pct": r"\Processor Information(*)\% Processor Utility",
        "time_pct": r"\Processor Information(*)\% Processor Time",
    }

    def __init__(self) -> None:
        self.available = False
        self.error: str | None = None
        self._primed = False
        if sys.platform != "win32":
            self.error = "not Windows"
            return
        try:
            self._pdh = ctypes.WinDLL("pdh.dll")
            self._query = ctypes.c_void_p()
            if self._pdh.PdhOpenQueryW(None, None, ctypes.byref(self._query)) != 0:
                raise OSError("PdhOpenQueryW failed")
            self._counters = {}
            for name, path in self.COUNTERS.items():
                handle = ctypes.c_void_p()
                status = self._pdh.PdhAddEnglishCounterW(self._query, ctypes.c_wchar_p(path), None,
                                                        ctypes.byref(handle))
                if status != 0:
                    raise OSError(f"{path}: 0x{status & 0xFFFFFFFF:08X}")
                self._counters[name] = handle
            self.available = True
        except Exception as error:  # noqa: BLE001 - recorded
            self.error = f"{type(error).__name__}: {error}"

    def _array(self, handle) -> dict[str, float]:
        size, count = ctypes.c_uint32(0), ctypes.c_uint32(0)
        status = self._pdh.PdhGetFormattedCounterArrayW(handle, PDH_FMT_DOUBLE, ctypes.byref(size),
                                                       ctypes.byref(count), None)
        if (status & 0xFFFFFFFF) != PDH_MORE_DATA:
            return {}
        buf = (ctypes.c_byte * size.value)()
        if self._pdh.PdhGetFormattedCounterArrayW(handle, PDH_FMT_DOUBLE, ctypes.byref(size),
                                                  ctypes.byref(count), buf) != 0:
            return {}
        items = ctypes.cast(buf, ctypes.POINTER(_FmtItemD))
        return {items[i].szName: float(items[i].FmtValue.doubleValue) for i in range(count.value)}

    def read(self) -> dict[str, Any] | None:
        """Per logical processor index: nominal, effective MHz, utility and time %. ``None`` until primed."""
        if not self.available or self._pdh.PdhCollectQueryData(self._query) != 0:
            return None
        if not self._primed:
            self._primed = True
            return None
        raw = {k: self._array(h) for k, h in self._counters.items()}
        out: dict[str, Any] = {}
        for inst, nominal in raw["nominal_mhz"].items():
            group, _, idx = inst.partition(",")
            if not idx.isdigit():
                continue  # _Total entries
            perf = raw["performance_pct"].get(inst)
            out[idx] = {"effective_mhz": nominal * perf / 100 if perf is not None else None,
                        "utility_pct": raw["utility_pct"].get(inst), "time_pct": raw["time_pct"].get(inst)}
        return {"per_cpu": {int(k): v for k, v in sorted(out.items(), key=lambda kv: int(kv[0]))}}

    def close(self) -> None:
        if self.available:
            self._pdh.PdhCloseQuery(self._query)
            self.available = False


class _LastInput(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint32)]


def user_idle_seconds() -> float | None:
    if sys.platform != "win32":
        return None
    try:
        info = _LastInput(ctypes.sizeof(_LastInput), 0)
        if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
            return None
        tick = ctypes.windll.kernel32.GetTickCount() & 0xFFFFFFFF
        return ((tick - info.dwTime) & 0xFFFFFFFF) / 1000.0
    except (OSError, AttributeError):
        return None


def foreground_process() -> dict[str, Any] | None:
    if sys.platform != "win32":
        return None
    try:
        hwnd = ctypes.windll.user32.GetForegroundWindow()
        pid = ctypes.c_ulong(0)
        ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        name = None
        try:
            import psutil

            name = psutil.Process(pid.value).name()
        except Exception:  # noqa: BLE001
            pass
        return {"pid": int(pid.value), "name": name}
    except (OSError, AttributeError):
        return None
