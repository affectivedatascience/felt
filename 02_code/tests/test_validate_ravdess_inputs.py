"""Tests for RAVDESS input inventory validation."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tools.validate_ravdess_inputs import audit_inputs, validate_inputs  # noqa: E402


def test_audit_classifies_full_and_video_only_inputs(tmp_path: Path) -> None:
    actor = tmp_path / "Actor_01"
    actor.mkdir()
    (actor / "01-01-01-01-01-01-01.mp4").write_bytes(b"full")
    (actor / "02-01-01-01-01-01-01.mp4").write_bytes(b"video")

    rows, summary = audit_inputs(tmp_path)

    assert len(rows) == 2
    assert summary["counts"]["full_av_speech"] == 1
    assert summary["counts"]["video_only_speech"] == 1
    assert not summary["passed"]


def test_audit_rejects_filename_actor_folder_mismatch(tmp_path: Path) -> None:
    actor = tmp_path / "Actor_02"
    actor.mkdir()
    (actor / "01-01-01-01-01-01-01.mp4").write_bytes(b"full")

    _, summary = audit_inputs(tmp_path)

    assert any("does not match folder" in error for error in summary["errors"])


def test_validate_numeric_inputs_limits_selection_but_checks_entire_inventory(
    tmp_path: Path, monkeypatch,
) -> None:
    from tools import validate_ravdess_inputs as validator

    actor = tmp_path / "01"
    actor.mkdir()
    stems = ["01-01-01-01-01-01-01", "01-02-01-01-01-01-01", "02-01-01-01-01-01-01"]
    for stem in stems:
        (actor / f"{stem}.mp4").write_bytes(b"clip")
    (actor / "03-01-01-01-01-01-01.wav").write_bytes(b"audio")
    monkeypatch.setattr(validator, "EXPECTED_COUNTS", {"all_mp4": 3, "full_av": 2, "video_only": 1})

    rows, summary = audit_inputs(tmp_path)
    assert summary["passed"]
    assert "selected_stems" not in summary
    assert [row["relative_path"] for row in rows] == [f"01/{stem}.mp4" for stem in stems]
    assert [row["selected_for_felt"] for row in rows] == [True, True, False]

    rows, summary = audit_inputs(tmp_path, stems=[stems[1]])
    assert summary["passed"]
    assert summary["selected_stems"] == [stems[1]]
    assert [row["selected_for_felt"] for row in rows] == [False, True, False]
    assert [p.name for p in tmp_path.iterdir()] == ["01"]

    _, summary = audit_inputs(tmp_path, stems=[stems[2], "missing"])
    assert not summary["passed"]
    assert all(any(stem in error for error in summary["errors"]) for stem in [stems[2], "missing"])


def test_ambiguous_inputs_are_rejected(tmp_path: Path) -> None:
    for name in ["Actor_01", "01"]:
        (tmp_path / name).mkdir()
    _, summary = audit_inputs(tmp_path)
    assert any("Ambiguous" in error for error in summary["errors"])


def test_validation_reports_cannot_overwrite_originals(tmp_path: Path) -> None:
    source = tmp_path / "inputs" / "01" / "01-01-01-01-01-01-01.mp4"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"original")
    with pytest.raises(ValueError, match="outside"):
        validate_inputs(tmp_path / "inputs", source, tmp_path / "inventory.csv")
    assert source.read_bytes() == b"original"
    assert not (tmp_path / "inventory.csv").exists()
