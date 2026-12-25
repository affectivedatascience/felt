"""Tracking options shared by the release runner and the standalone extractor."""

from __future__ import annotations

import os
import sys

DEVICES = ("cpu", "cuda", "mps")
DEFAULT_DEVICE = "cpu" if sys.platform == "darwin" else "cuda"


def configure_compute_environment(device: str) -> None:
    """Configure native pools before importing Py-Feat, PyTorch or NumPy."""
    if device == "mps":
        # PyTorch reads this at import time. Only unsupported operators fall back.
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    if device in ("cpu", "mps"):
        # Parallelize across files. In particular, avoid competing OpenMP
        # runtimes in macOS xgboost and torch wheels.
        for name in (
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
        ):
            os.environ[name] = "1"


def check_mps_available(torch) -> None:
    mps = getattr(torch.backends, "mps", None)
    if mps is None or not mps.is_available():
        raise RuntimeError(
            "MPS is unavailable. Use --device cpu or install a native Apple Silicon "
            "PyTorch build on a Mac with Metal support."
        )
