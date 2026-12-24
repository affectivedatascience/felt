"""Locate FFmpeg for TorchCodec, imageio and decoded frame checks."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Iterator, MutableMapping
from pathlib import Path
from typing import Any

_FFMPEG_DLL_HANDLE: Any = None
_MACOS = sys.platform == "darwin"
_WINDOWS = os.name == "nt"
_DYLD_FALLBACK = "DYLD_FALLBACK_LIBRARY_PATH"


def _version_key(path: Path) -> tuple[int, ...]:
    try:
        return tuple(int(part) for part in path.name.split("."))
    except ValueError:
        return ()


def ffmpeg_major(bin_dir: Path) -> int | None:
    """Return the installed FFmpeg major version, or ``None`` if unavailable."""
    executable_name = "ffmpeg.exe" if _WINDOWS else "ffmpeg"
    executable = bin_dir / executable_name
    if not executable.is_file():
        return None
    try:
        result = subprocess.run(
            [str(executable), "-version"],
            check=True,
            capture_output=True,
            text=True,
        )
        first_line = result.stdout.splitlines()[0]
        version = first_line.split("version", maxsplit=1)[1].strip().split()[0]
        return int(version.split(".", maxsplit=1)[0])
    except (IndexError, OSError, subprocess.SubprocessError, ValueError):
        return None


def _is_shared_build(bin_dir: Path) -> bool:
    if _WINDOWS:
        return any(bin_dir.glob("avcodec-*.dll"))
    if _MACOS:
        return any((bin_dir.parent / "lib").glob("libavcodec.*.dylib"))
    return True


def _validate_bin(bin_dir: Path) -> Path:
    candidate = bin_dir.expanduser().resolve()
    if not candidate.is_dir():
        raise FileNotFoundError(f"FFmpeg bin directory not found: {candidate}")
    major = ffmpeg_major(candidate)
    if major is None or not 4 <= major <= 8:
        raise ValueError(
            f"TorchCodec requires FFmpeg 4-8; found {major or 'unknown'} "
            f"in {candidate}"
        )
    if not _is_shared_build(candidate):
        raise ValueError(f"FFmpeg shared libraries were not found for {candidate}")
    return candidate


def _homebrew_bins() -> Iterator[Path]:
    """Include keg-only formulae, even when a newer FFmpeg shadows them."""
    prefixes = [os.environ.get("HOMEBREW_PREFIX"), "/opt/homebrew", "/usr/local"]
    for prefix in dict.fromkeys(prefixes):
        if prefix:
            for formula in ("ffmpeg", "ffmpeg@8", "ffmpeg@7", "ffmpeg@6", "ffmpeg@5", "ffmpeg@4"):
                yield Path(prefix) / "opt" / formula / "bin"


def resolve_ffmpeg_bin(explicit: Path | None = None) -> Path | None:
    """Resolve an explicit bin or FFMPEG_DIR, then try PATH, Homebrew or Scoop.

    Never silently override an explicit request with a different installation.
    FFMPEG_DIR may name either the installation root or its bin folder.
    """
    if explicit is not None:
        return _validate_bin(explicit)

    configured = os.environ.get("FFMPEG_DIR")
    if configured:
        root = Path(configured).expanduser()
        candidate = root / "bin" if (root / "bin").is_dir() else root
        return _validate_bin(candidate)

    executable = shutil.which("ffmpeg")
    candidates = [Path(executable).resolve().parent] if executable else []
    if _MACOS:
        candidates.extend(path.resolve() for path in _homebrew_bins() if path.is_dir())
    for candidate in dict.fromkeys(candidates):
        try:
            return _validate_bin(candidate)
        except (FileNotFoundError, ValueError):
            continue

    if _WINDOWS:
        scoop_root = Path.home() / "scoop" / "apps" / "ffmpeg-shared"
        if scoop_root.is_dir():
            # Scoop's versioned directories remain authoritative even if the
            # executable prints a non-numeric development build identifier.
            for folder in sorted(scoop_root.iterdir(), key=_version_key, reverse=True):
                key = _version_key(folder)
                if key and 4 <= key[0] <= 8 and _is_shared_build(folder / "bin"):
                    return (folder / "bin").resolve()
    return None


def _prepend(env: MutableMapping[str, str], name: str, path: Path) -> None:
    entries = env[name].split(os.pathsep) if env.get(name) else []
    env[name] = os.pathsep.join([str(path), *(p for p in entries if p != str(path))])


def configure_ffmpeg_environment(env: MutableMapping[str, str], ffmpeg_bin: Path) -> None:
    """Use the same installation for the CLI, imageio and spawned workers."""
    env["FFMPEG_DIR"] = str(ffmpeg_bin)
    _prepend(env, "PATH", ffmpeg_bin)
    env["IMAGEIO_FFMPEG_EXE"] = str(ffmpeg_bin / ("ffmpeg.exe" if _WINDOWS else "ffmpeg"))
    if _MACOS:
        _prepend(env, _DYLD_FALLBACK, ffmpeg_bin.parent / "lib")


def prepare_ffmpeg_cli(explicit: Path | None = None) -> Path | None:
    """Prepare a standalone CLI before any side effects or Py-Feat imports.

    dyld reads its environment at process startup. A direct macOS CLI invocation
    needs one re-exec for a keg-only FFmpeg. The release runner already passes
    this environment to child processes, so those never need to restart.
    """
    ffmpeg_bin = resolve_ffmpeg_bin(explicit)
    if ffmpeg_bin is None:
        if _MACOS:
            raise FileNotFoundError(
                "TorchCodec requires shared FFmpeg 4-8. Install with 'brew install ffmpeg@8' "
                "or set FFMPEG_DIR to a compatible installation."
            )
        return None

    old_search_path = os.environ.get(_DYLD_FALLBACK)
    configure_ffmpeg_environment(os.environ, ffmpeg_bin)
    if _MACOS and old_search_path != os.environ[_DYLD_FALLBACK]:
        if os.environ.get("_FELT_DYLD_REEXEC") == str(ffmpeg_bin):
            raise RuntimeError("Python stripped the dyld search path. Use a uv-managed Python.")
        os.environ["_FELT_DYLD_REEXEC"] = str(ffmpeg_bin)
        os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])
    return ffmpeg_bin


def configure_ffmpeg_dlls(ffmpeg_bin: str | Path | None) -> None:
    """Register FFmpeg DLLs before importing TorchCodec/Py-Feat on Windows."""
    global _FFMPEG_DLL_HANDLE
    if _WINDOWS and ffmpeg_bin:
        _FFMPEG_DLL_HANDLE = os.add_dll_directory(str(ffmpeg_bin))


def resolve_ffprobe(ffmpeg_bin: Path | None) -> Path | None:
    """Locate ffprobe alongside FFmpeg, falling back to ``PATH``."""
    executable_name = "ffprobe.exe" if _WINDOWS else "ffprobe"
    if ffmpeg_bin is not None:
        candidate = ffmpeg_bin / executable_name
        if candidate.is_file():
            return candidate
    executable = shutil.which("ffprobe")
    return Path(executable).resolve() if executable else None
