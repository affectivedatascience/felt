"""Tests for safe RAVDESS archive preparation."""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import pytest

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tools import prepare_ravdess_inputs as prepare
from tools.prepare_ravdess_inputs import extract_archive


def make_archive(
    path: Path,
    *,
    actor: int = 1,
    channel: str = "Speech",
    count: int | None = None,
) -> dict[str, bytes]:
    channel_code = "01" if channel == "Speech" else "02"
    expected_count = 120 if channel == "Speech" else 88
    contents = {
        f"Actor_{actor:02}/01-{channel_code}-01-01-01-{index:03}-{actor:02}.mp4": (
            f"video-{index}".encode()
        )
        for index in range(count if count is not None else expected_count)
    }
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in contents.items():
            archive.writestr(name, content)
    return contents


def test_extract_archive_places_actor_files_and_is_rerunnable(tmp_path: Path) -> None:
    archive_path = tmp_path / "Video_Speech_Actor_01.zip"
    contents = make_archive(archive_path)
    input_dir = tmp_path / "input"

    assert extract_archive(archive_path, input_dir, overwrite=False) == (120, 0)
    assert extract_archive(archive_path, input_dir, overwrite=False) == (0, 120)
    first_name, first_content = next(iter(contents.items()))
    assert (input_dir / first_name).read_bytes() == first_content


def test_extract_archive_rejects_member_for_another_actor(tmp_path: Path) -> None:
    archive_path = tmp_path / "Video_Speech_Actor_01.zip"
    make_archive(archive_path, actor=2)

    with pytest.raises(ValueError, match="Unexpected member"):
        extract_archive(archive_path, tmp_path / "input", overwrite=False)


def test_extract_archive_rejects_incomplete_archive(tmp_path: Path) -> None:
    archive_path = tmp_path / "Video_Song_Actor_01.zip"
    make_archive(archive_path, channel="Song", count=1)

    with pytest.raises(ValueError, match="found 1, expected 88"):
        extract_archive(archive_path, tmp_path / "input", overwrite=False)


def test_extract_archive_requires_overwrite_for_different_file(tmp_path: Path) -> None:
    archive_path = tmp_path / "Video_Speech_Actor_01.zip"
    contents = make_archive(archive_path)
    input_dir = tmp_path / "input"
    first_name = next(iter(contents))
    destination = input_dir / first_name
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"different")

    with pytest.raises(FileExistsError, match="Use --overwrite"):
        extract_archive(archive_path, input_dir, overwrite=False)

    assert extract_archive(archive_path, input_dir, overwrite=True) == (120, 0)
    assert destination.read_bytes() == contents[first_name]


def test_prepare_downloads_extracts_and_validates_complete_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exercise orchestration and real validation without network or source videos."""
    download_dir = tmp_path / "downloads"
    input_dir = tmp_path / "inputs"
    output_dir = tmp_path / "outputs"
    downloaded = []

    def fake_download(url: str, path: Path) -> None:
        downloaded.append(path.name)
        spec = prepare.archive_spec(path)
        per_modality = 60 if spec.channel_name == "Speech" else 44
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w") as archive:
            for modality in ("01", "02"):
                for index in range(per_modality):
                    name = (
                        f"Actor_{spec.actor_id:02}/{modality}-{spec.channel_code}"
                        f"-01-01-01-{index:03}-{spec.actor_id:02}.mp4"
                    )
                    archive.writestr(name, b"synthetic video")

    monkeypatch.setattr(prepare, "download_file", fake_download)
    monkeypatch.setattr(prepare, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(sys, "argv", [
        "prepare_ravdess_inputs.py", "--download-dir", str(download_dir),
        "--input-dir", str(input_dir),
    ])

    prepare.main()

    summary = json.loads((output_dir / "qc/ravdess_input_summary.json").read_text())
    assert len(downloaded) == 47
    assert "Video_Song_Actor_18.zip" not in downloaded
    assert summary["passed"]
    assert summary["counts"]["all_mp4"] == 4904
    assert summary["counts"]["full_av"] == 2452
    assert summary["input_root"] == str(input_dir.resolve())
    assert len((output_dir / "qc/ravdess_input_manifest.csv").read_text().splitlines()) == 4905
    assert "ready for FELT v2 extraction" in capsys.readouterr().out


def test_prepare_skip_download_fails_validation_for_incomplete_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    archive_path = tmp_path / "Video_Speech_Actor_01.zip"
    make_archive(archive_path)
    output_dir = tmp_path / "outputs"
    monkeypatch.setattr(prepare, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(prepare, "build_download_tasks", lambda: [("unused", archive_path)])

    def unexpected_download(*args: object) -> None:
        pytest.fail("--skip-download must not download archives")

    monkeypatch.setattr(prepare, "download_file", unexpected_download)
    monkeypatch.setattr(sys, "argv", [
        "prepare_ravdess_inputs.py", "--skip-download",
        "--download-dir", str(tmp_path), "--input-dir", str(tmp_path / "inputs"),
    ])

    with pytest.raises(SystemExit) as exc:
        prepare.main()

    assert exc.value.code == 1
    summary = json.loads((output_dir / "qc/ravdess_input_summary.json").read_text())
    assert not summary["passed"]
    assert (output_dir / "qc/ravdess_input_manifest.csv").is_file()
    assert "ready for FELT v2 extraction" not in capsys.readouterr().out
