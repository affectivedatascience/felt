"""Tests for channel-specific archives and their checksum manifest."""

from __future__ import annotations

import json
import zipfile
from argparse import Namespace
from pathlib import Path

import pytest

from tools import create_motion_channel_archives as channels
from tools.create_release_archives import build_archive_specs, sha256_file


def configure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, dry_run: bool = False,
) -> Namespace:
    monkeypatch.setattr("tools.release_metadata.WORKING_WIDTHS", {"01_raw_motion": 4, "02_smoothed_motion": 3})
    args = Namespace(
        raw_root=tmp_path / "raw", smoothed_root=tmp_path / "smooth",
        video_root=tmp_path / "video", output_dir=tmp_path / "out",
        dry_run=dry_run, overwrite=False,
    )
    for root in (args.raw_root, args.smoothed_root):
        for channel, code in (("speech", "01"), ("song", "02")):
            actor = root / channel / "Actor_01"
            actor.mkdir(parents=True)
            stem = f"01-{code}-01-01-01-01-01"
            path = actor / f"{stem}.csv"
            if root == args.raw_root:
                path.write_text(f",value,input,frame\n0,1,Actor_01/{stem}.mp4,0\n")
            else:
                path.write_text(f"frame,value,input\n0,1,Actor_01/{stem}.mp4\n")
    monkeypatch.setattr(channels, "parse_args", lambda: args)
    monkeypatch.setattr(channels, "validate_qc_evidence", lambda args: {})

    def small_inventory(spec: channels.ArchiveSpec) -> list[Path]:
        # Keep production inventory requirements visible while using tiny ZIPs.
        assert spec.expected_file_count == (1440 if spec.source_root.name == "speech" else 1012)
        return sorted(spec.source_root.rglob("*.csv"))

    monkeypatch.setattr(channels, "collect_files", small_inventory)
    return args


def test_channel_archives_preserve_member_roots_and_write_matching_checksums(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = configure(tmp_path, monkeypatch)
    channels.main()
    records = json.loads((args.output_dir / "motion_channel_manifest.json").read_text())
    assert [record["archive_name"] for record in records] == [
        "raw_motion_speech.zip", "raw_motion_song.zip",
        "smoothed_motion_speech.zip", "smoothed_motion_song.zip",
    ]
    specs = build_archive_specs(args)
    for index, record in enumerate(records):
        archive_path = args.output_dir / record["archive_name"]
        channel = "speech" if index % 2 == 0 else "song"
        assert record["archive_sha256"] == sha256_file(archive_path)
        assert record["file_count"] == 1
        assert record["compression"] == "deflate-9"
        with zipfile.ZipFile(archive_path) as archive:
            assert len(archive.namelist()) == 1
            label = f",Audiovisual,{channel.title()},Neutral,Normal,S1,R1,A1,0.000000000,"
            assert label.encode() in archive.read(archive.namelist()[0])
            assert archive.namelist()[0].startswith(f"{specs[index // 2].member_root}/{channel}/Actor_01/")
    assert (args.output_dir / "motion_channel_SHA256SUMS.txt").read_text().splitlines() == [
        f"{record['archive_sha256']}  {record['archive_name']}" for record in records
    ]


def test_channel_dry_run_does_not_write_archives(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = configure(tmp_path, monkeypatch, dry_run=True)
    channels.main()
    assert not args.output_dir.exists()


def test_channel_mismatch_is_rejected_before_writing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = configure(tmp_path, monkeypatch)
    path = next((args.raw_root / "speech").rglob("*.csv"))
    path.rename(path.with_name(path.name.replace("01-01-", "01-02-", 1)))
    with pytest.raises(ValueError, match="Incorrect RAVDESS channel"):
        channels.main()
    assert not args.output_dir.exists()


def test_misaligned_overwrite_preserves_previous_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = configure(tmp_path, monkeypatch)
    channels.main()
    baseline = {p: p.read_bytes() for p in args.output_dir.iterdir()}
    raw = next((args.raw_root / "speech").rglob("*.csv"))
    raw.write_text(raw.read_text().replace("0,1,", "0,2,"))
    smooth = next((args.smoothed_root / "song").rglob("*.csv"))
    smooth.write_text(smooth.read_text() + f"1,2,Actor_01/{smooth.stem}.mp4\n")
    args.overwrite = True
    with pytest.raises(ValueError, match="frame counts"):
        channels.main()
    assert {p: p.read_bytes() for p in args.output_dir.iterdir()} == baseline
