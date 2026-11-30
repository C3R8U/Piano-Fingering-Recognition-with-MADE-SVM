"""Record experiment settings, progress and outcome as UTF-8 JSON Lines."""

from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path, PurePath
import platform
import time
from uuid import uuid4


PACKAGES = ("numpy", "scipy", "scikit-learn", "matplotlib", "threadpoolctl")


def _memory_bytes():
    """Get the total physical memory visible to the operating system."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", wintypes.DWORD), ("memory_load", wintypes.DWORD),
                ("physical_total", ctypes.c_ulonglong), ("physical_available", ctypes.c_ulonglong),
                ("page_file_total", ctypes.c_ulonglong), ("page_file_available", ctypes.c_ulonglong),
                ("virtual_total", ctypes.c_ulonglong), ("virtual_available", ctypes.c_ulonglong),
                ("extended_virtual_available", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        try:
            ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        except (AttributeError, OSError):
            return None
        return status.physical_total if ok else None
    if hasattr(os, "sysconf"):
        try:
            page_count = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError):
            return None
        if page_count > 0 and page_size > 0:
            return page_count * page_size
    return None


def runtime_details():
    """Report local software and CPU capabilities without device identifiers."""
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "system": platform.system(),
        "system_release": platform.release(),
        "architecture": platform.machine(),
        "processor": platform.processor() or None,
        "logical_processors": os.cpu_count(),
        "physical_memory_bytes": _memory_bytes(),
        "dependencies": versions,
    }


def _json_value(value):
    """Allow scientific arrays, scalar values and settings in event fields."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, PurePath):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return _json_value(asdict(value))
    if type(value).__module__.split(".", 1)[0] == "numpy" and hasattr(value, "tolist"):
        return _json_value(value.tolist())
    raise TypeError(f"Unsupported log value type: {type(value).__qualname__}")


class RunLog:
    """Append one record per event and preserve distinct attempts in a shared file.

    Call ``event`` from the main process. When work runs in subprocesses, log
    their completed tasks in the parent so only one writer uses the file.
    """

    def __init__(self, path, *, experiment, settings=None):
        self.path = Path(path)
        self.experiment = experiment
        self.settings = settings if settings is not None else {}
        self._stream = None

    def __enter__(self):
        if self._stream is not None:
            raise RuntimeError("This experiment log is already open.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._run_id = uuid4().hex
        self._started = time.perf_counter()
        self._stream = self.path.open("a", encoding="utf-8", newline="\n")
        try:
            self.event("run_started", settings=self.settings, runtime=runtime_details())
        except BaseException:
            self._stream.close()
            self._stream = None
            raise
        return self

    def event(self, event_name, **fields):
        """Write and flush a progress record so other processes can read it."""
        if self._stream is None:
            raise RuntimeError("Open the experiment log before recording events.")
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "elapsed_seconds": round(time.perf_counter() - self._started, 6),
            "experiment": self.experiment,
            "run_id": self._run_id,
            "event": event_name,
            "details": fields,
        }
        self._stream.write(json.dumps(_json_value(record), ensure_ascii=False, allow_nan=False) + "\n")
        self._stream.flush()

    def __exit__(self, error_type, error, traceback):
        try:
            if error_type is None:
                self.event("run_finished")
            else:
                try:
                    self.event("run_failed", error_type=error_type.__name__, message=str(error))
                except OSError:
                    # A write failure must not obscure the original exception.
                    pass
        finally:
            self._stream.close()
            self._stream = None
        return False
