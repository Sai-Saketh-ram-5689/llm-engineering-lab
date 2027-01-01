"""Windows GPU memory counters via the PDH API (ctypes, no dependencies).

Windows (WDDM) exposes per-process GPU memory as performance counters:

* ``\\GPU Process Memory(pid_<PID>_luid_<LUID>_phys_0)\\Dedicated Usage``
* ``\\GPU Process Memory(pid_<PID>_luid_<LUID>_phys_0)\\Shared Usage``

"Shared Usage" is system RAM that the GPU driver has mapped for that process
on that adapter. When the NVIDIA "sysmem fallback" spills CUDA allocations
out of VRAM, this counter grows, so it is a **direct** measurement of spill.
Without it, spill can only be **inferred** from PyTorch reserved memory
exceeding dedicated VRAM.

The NVIDIA adapter is identified as the LUID where this process has the
largest dedicated usage (CUDA must be initialised first).

All functions return ``None`` on non-Windows systems or on any PDH failure.
"""

from __future__ import annotations

import ctypes
import os
import sys
from typing import Any

PDH_FMT_LARGE = 0x00000400
PDH_MORE_DATA = 0x800007D2
ERROR_SUCCESS = 0


class _FmtValue(ctypes.Structure):
    # PDH_FMT_COUNTERVALUE: DWORD CStatus; union { ... LONGLONG largeValue; ... }
    _fields_ = [("CStatus", ctypes.c_uint32), ("largeValue", ctypes.c_longlong)]


class _FmtItem(ctypes.Structure):
    _fields_ = [("szName", ctypes.c_wchar_p), ("FmtValue", _FmtValue)]


class PdhGpuMemory:
    """Reads GPU process/adapter memory counters. Create once, call ``read()``."""

    COUNTERS = {
        "proc_dedicated": r"\GPU Process Memory(*)\Dedicated Usage",
        "proc_shared": r"\GPU Process Memory(*)\Shared Usage",
        "adapter_dedicated": r"\GPU Adapter Memory(*)\Dedicated Usage",
        "adapter_shared": r"\GPU Adapter Memory(*)\Shared Usage",
    }

    def __init__(self, pid: int | None = None) -> None:
        self.available = False
        self.error: str | None = None
        self.pid = pid or os.getpid()
        self.luid: str | None = None
        if sys.platform != "win32":
            self.error = "not Windows"
            return
        try:
            self._pdh = ctypes.WinDLL("pdh.dll")
            self._query = ctypes.c_void_p()
            status = self._pdh.PdhOpenQueryW(None, None, ctypes.byref(self._query))
            if status != ERROR_SUCCESS:
                raise OSError(f"PdhOpenQueryW status 0x{status & 0xFFFFFFFF:08X}")
            self._counters: dict[str, ctypes.c_void_p] = {}
            for name, path in self.COUNTERS.items():
                handle = ctypes.c_void_p()
                status = self._pdh.PdhAddEnglishCounterW(
                    self._query, ctypes.c_wchar_p(path), None, ctypes.byref(handle)
                )
                if status != ERROR_SUCCESS:
                    raise OSError(f"PdhAddEnglishCounterW({path}) status 0x{status & 0xFFFFFFFF:08X}")
                self._counters[name] = handle
            self.available = True
        except Exception as error:  # noqa: BLE001 - recorded as unavailable
            self.error = f"{type(error).__name__}: {error}"

    def _array(self, handle: ctypes.c_void_p) -> dict[str, int]:
        size = ctypes.c_uint32(0)
        count = ctypes.c_uint32(0)
        status = self._pdh.PdhGetFormattedCounterArrayW(
            handle, PDH_FMT_LARGE, ctypes.byref(size), ctypes.byref(count), None
        )
        if (status & 0xFFFFFFFF) != PDH_MORE_DATA:
            return {}
        buffer = (ctypes.c_byte * size.value)()
        status = self._pdh.PdhGetFormattedCounterArrayW(
            handle, PDH_FMT_LARGE, ctypes.byref(size), ctypes.byref(count), buffer
        )
        if status != ERROR_SUCCESS:
            return {}
        items = ctypes.cast(buffer, ctypes.POINTER(_FmtItem))
        return {items[i].szName: int(items[i].FmtValue.largeValue) for i in range(count.value)}

    def read(self) -> dict[str, Any] | None:
        """Return MiB values for this process and its GPU adapter, or None."""
        if not self.available:
            return None
        if self._pdh.PdhCollectQueryData(self._query) != ERROR_SUCCESS:
            return None
        raw = {name: self._array(handle) for name, handle in self._counters.items()}
        prefix = f"pid_{self.pid}_"
        mine = {k: v for k, v in raw["proc_dedicated"].items() if k.startswith(prefix)}
        if self.luid is None and mine:
            best = max(mine, key=mine.get)
            if mine[best] > 0:
                self.luid = best[len(prefix):]  # e.g. luid_0x..._0x..._phys_0
        if self.luid is None:
            return {"luid": None}
        proc_key, mib = prefix + self.luid, 2**20
        return {
            "luid": self.luid,
            "proc_dedicated_mib": raw["proc_dedicated"].get(proc_key, 0) / mib,
            "proc_shared_mib": raw["proc_shared"].get(proc_key, 0) / mib,
            "adapter_dedicated_mib": raw["adapter_dedicated"].get(self.luid, 0) / mib,
            "adapter_shared_mib": raw["adapter_shared"].get(self.luid, 0) / mib,
        }

    def close(self) -> None:
        """Release the PDH query."""
        if self.available:
            try:
                self._pdh.PdhCloseQuery(self._query)
            except Exception:
                pass
            self.available = False
