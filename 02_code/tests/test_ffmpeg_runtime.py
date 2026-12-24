from __future__ import annotations

from pathlib import Path

import pytest

from utils import ffmpeg_runtime


def test_explicit_bin_is_resolved_after_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_dir = tmp_path / "ffmpeg" / "bin"
    bin_dir.mkdir(parents=True)
    monkeypatch.setattr(ffmpeg_runtime, "ffmpeg_major", lambda _path: 7)
    monkeypatch.setattr(ffmpeg_runtime, "_is_shared_build", lambda _path: True)

    assert ffmpeg_runtime.resolve_ffmpeg_bin(bin_dir) == bin_dir.resolve()


def test_ffmpeg_dir_accepts_installation_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_root = tmp_path / "ffmpeg"
    bin_dir = install_root / "bin"
    bin_dir.mkdir(parents=True)
    monkeypatch.setenv("FFMPEG_DIR", str(install_root))
    monkeypatch.setattr(ffmpeg_runtime, "ffmpeg_major", lambda _path: 6)
    monkeypatch.setattr(ffmpeg_runtime, "_is_shared_build", lambda _path: True)

    assert ffmpeg_runtime.resolve_ffmpeg_bin() == bin_dir.resolve()


def test_rejects_unsupported_explicit_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setattr(ffmpeg_runtime, "ffmpeg_major", lambda _path: 9)

    with pytest.raises(ValueError, match="requires FFmpeg 4-8"):
        ffmpeg_runtime.resolve_ffmpeg_bin(bin_dir)


def test_homebrew_fallback_when_path_has_incompatible_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ffmpeg_runtime, "_MACOS", True)
    monkeypatch.delenv("FFMPEG_DIR", raising=False)
    monkeypatch.setenv("HOMEBREW_PREFIX", str(tmp_path))
    path_bin = tmp_path / "opt" / "ffmpeg" / "bin"
    keg_bin = tmp_path / "opt" / "ffmpeg@8" / "bin"
    path_bin.mkdir(parents=True)
    keg_bin.mkdir(parents=True)
    monkeypatch.setattr(ffmpeg_runtime.shutil, "which", lambda _: str(path_bin / "ffmpeg"))
    monkeypatch.setattr(ffmpeg_runtime, "ffmpeg_major", lambda path: 8 if path == keg_bin else 9)
    monkeypatch.setattr(ffmpeg_runtime, "_is_shared_build", lambda _: True)

    assert ffmpeg_runtime.resolve_ffmpeg_bin() == keg_bin
    with pytest.raises(ValueError, match="requires FFmpeg 4-8"):
        ffmpeg_runtime.resolve_ffmpeg_bin(path_bin)


@pytest.mark.skipif(ffmpeg_runtime.os.name == "nt", reason="POSIX shared libraries")
def test_macos_rejects_static_ffmpeg_without_dylibs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ffmpeg_runtime, "_MACOS", True)
    monkeypatch.setattr(ffmpeg_runtime, "ffmpeg_major", lambda _: 8)
    (tmp_path / "bin").mkdir()
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "libavcodec.a").touch()
    with pytest.raises(ValueError, match="shared libraries"):
        ffmpeg_runtime.resolve_ffmpeg_bin(tmp_path / "bin")
    (tmp_path / "lib" / "libavcodec.62.dylib").touch()
    assert ffmpeg_runtime.resolve_ffmpeg_bin(tmp_path / "bin") == tmp_path / "bin"


def test_environment_for_runner_and_spawned_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ffmpeg_runtime, "_MACOS", True)
    env = {"PATH": "existing-bin", "DYLD_FALLBACK_LIBRARY_PATH": "existing-lib"}
    bin_dir = tmp_path / "bin"
    ffmpeg_runtime.configure_ffmpeg_environment(env, bin_dir)
    ffmpeg_runtime.configure_ffmpeg_environment(env, bin_dir)

    assert env["FFMPEG_DIR"] == str(bin_dir)
    assert env["PATH"].split(ffmpeg_runtime.os.pathsep) == [str(bin_dir), "existing-bin"]
    assert Path(env["IMAGEIO_FFMPEG_EXE"]).parent == bin_dir
    assert env["DYLD_FALLBACK_LIBRARY_PATH"].split(ffmpeg_runtime.os.pathsep) == [
        str(tmp_path / "lib"), "existing-lib"
    ]


def test_macos_cli_sets_loader_path_before_importing_and_only_restarts_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ffmpeg_runtime, "_MACOS", True)
    monkeypatch.setattr(ffmpeg_runtime, "resolve_ffmpeg_bin", lambda _: tmp_path / "bin")
    monkeypatch.setattr(ffmpeg_runtime.os, "environ", {})
    calls = []
    monkeypatch.setattr(ffmpeg_runtime.os, "execv", lambda exe, args: calls.append((exe, args)))
    ffmpeg_runtime.prepare_ffmpeg_cli()
    ffmpeg_runtime.prepare_ffmpeg_cli()

    assert len(calls) == 1
    assert calls[0][1][1:] == ffmpeg_runtime.sys.orig_argv[1:]
    assert ffmpeg_runtime.os.environ["DYLD_FALLBACK_LIBRARY_PATH"] == str(tmp_path / "lib")


def test_non_mac_environment_does_not_change_loader_search_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ffmpeg_runtime, "_MACOS", False)
    env = {"PATH": "existing-bin"}
    ffmpeg_runtime.configure_ffmpeg_environment(env, tmp_path)
    assert "DYLD_FALLBACK_LIBRARY_PATH" not in env
    executable = "ffmpeg.exe" if ffmpeg_runtime.os.name == "nt" else "ffmpeg"
    assert env["IMAGEIO_FFMPEG_EXE"] == str(tmp_path / executable)


def test_windows_scoop_fallback_keeps_latest_supported_shared_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ffmpeg_runtime, "_MACOS", False)
    monkeypatch.setattr(ffmpeg_runtime, "_WINDOWS", True)
    monkeypatch.delenv("FFMPEG_DIR", raising=False)
    monkeypatch.setattr(ffmpeg_runtime.shutil, "which", lambda _: None)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / "scoop" / "apps" / "ffmpeg-shared"
    for version in ("7.1.2", "8.0", "8.1", "9.0", "current"):
        folder = root / version / "bin"
        folder.mkdir(parents=True)
        if version != "8.1":
            (folder / "avcodec-62.dll").touch()
    assert ffmpeg_runtime.resolve_ffmpeg_bin() == root / "8.0" / "bin"
