"""fable-strategies: research lab for crypto perp strategies.

Importing this package lowers the process priority (this PC also runs live paper engines)
and caps numeric thread pools. Import `fable` BEFORE numpy/pandas in every script.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(os.path.dirname(os.path.dirname(__file__)), ".numba_cache"))
os.environ.setdefault("PYTHONUTF8", "1")

if os.name == "nt":  # BELOW_NORMAL_PRIORITY_CLASS, best effort
    try:
        import ctypes

        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    except Exception:  # pragma: no cover
        pass
