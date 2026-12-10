"""Locate and load the libiio C library before `iio` / `adi` are imported.

The project uses libiio 0.25 (``libiio.dll``, conda-forge build in ``.libiio``)
with pylibiio 0.25: the 0.2x stack matches the IIO daemon on the Pluto firmware
and handles buffer teardown reliably over USB. libiio 1.x (``libiio1.dll``) is
also supported if present.

pylibiio locates the DLL with ``ctypes.util.find_library`` (and 1.x also calls
``find_library("c")``, which returns ``None`` on modern Windows Pythons), so we
shim ``find_library`` to return the bundled DLL / the Universal CRT.
"""

from __future__ import annotations

import ctypes.util
import os
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DLL_NAMES = ("libiio.dll", "libiio1.dll")

_CANDIDATE_DIRS = [
    _PROJECT_ROOT / ".libiio" / "Library" / "bin",
    Path(os.environ["LIBIIO_DIR"]) if os.environ.get("LIBIIO_DIR") else None,
    Path(r"C:\Program Files\libiio"),
    Path(r"C:\Windows\System32"),
]

_loaded = False
_error: str | None = None


def _find_dll() -> Path | None:
    dirs = [d for d in _CANDIDATE_DIRS if d] + [Path(p) for p in
                                                 os.environ.get("PATH", "").split(os.pathsep) if p]
    for d in dirs:
        for name in _DLL_NAMES:
            if (d / name).is_file():
                return d / name
    return None


def ensure_libiio() -> bool:
    """Prepare the environment so ``import iio`` works. Returns True on success."""
    global _loaded, _error
    if _loaded:
        return True
    if sys.platform == "win32":
        dll = _find_dll()
        if dll is None:
            _error = ("libiio.dll not found. Install it with "
                      "'conda create -p .libiio -c conda-forge libiio=0.25' "
                      "or set LIBIIO_DIR.")
            return False
        os.add_dll_directory(str(dll.parent))
        os.environ["PATH"] = str(dll.parent) + os.pathsep + os.environ.get("PATH", "")
        original = ctypes.util.find_library

        def _find_library(name: str):
            if name == "c":
                return "ucrtbase"
            if name.lower().startswith("libiio"):
                return str(dll)
            return original(name)

        ctypes.util.find_library = _find_library
    try:
        import iio  # noqa: F401
    except Exception as exc:  # pragma: no cover - environment dependent
        _error = f"Failed to load libiio: {exc}"
        return False
    _loaded = True
    return True


def last_error() -> str | None:
    return _error
