"""Tests for deterministic FELT v2 release packaging."""

from __future__ import annotations

import json
import sys
import zipfile
from argparse import Namespace
from dataclasses import replace
from pathlib import Path

import pytest

from tools import create_release_archives as archives
from tools.create_release_archives import (
    ArchiveSpec,
    collect_files,
    create_archive,
    member_name,
    sha256_file,
    validate_qc_evidence,
    verify_archive,
)


def sample_spec(root: Path, archive_name: str = "sample.zip") -> ArchiveSpec:
    return ArchiveSpec(
        archive_name=archive_name,
        source_root=root.resolve(),
        member_root="component",
        suffix=".csv",
        expected_file_count=2,
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    )


def make_sample_files(root: Path) -> None:
    for relative, content in (
        (Path("song/Actor_01/b.csv"), "frame,value\n0,2\n"),
        (Path("speech/Actor_01/a.csv"), "frame,value\n0,1\n"),
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def test_collect_files_requires_exact_nonempty_inventory(tmp_path: Path) -> None:
    make_sample_files(tmp_path)
    spec = sample_spec(tmp_path)

    files = collect_files(spec)

    assert [path.name for path in files] == ["b.csv", "a.csv"]
    assert [member_name(spec, path) for path in files] == [
        "component/song/Actor_01/b.csv",
        "component/speech/Actor_01/a.csv",
    ]


def test_collect_files_rejects_wrong_count(tmp_path: Path) -> None:
    (tmp_path / "only.csv").write_text("frame\n0\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"found 1 \.csv files; expected 2"):
        collect_files(sample_spec(tmp_path))


def test_archive_bytes_are_deterministic_and_verified(tmp_path: Path) -> None:
    source = tmp_path / "source"
    make_sample_files(source)
    files = collect_files(sample_spec(source))
    first_spec = sample_spec(source, "first.zip")
    second_spec = sample_spec(source, "second.zip")

    first = create_archive(first_spec, files, tmp_path / "out", overwrite=False)
    second = create_archive(second_spec, files, tmp_path / "out", overwrite=False)

    assert sha256_file(first) == sha256_file(second)
    expected = [member_name(first_spec, path) for path in files]
    verify_archive(first, expected)


@pytest.mark.parametrize("method", [zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED])
def test_archive_reuse_requires_matching_payloads(tmp_path: Path, method: int) -> None:
    source = tmp_path / "source"
    make_sample_files(source)
    spec = replace(sample_spec(source), compression=method)
    files = collect_files(spec)
    output = tmp_path / "out"
    archive = create_archive(spec, files, output, overwrite=False)
    original = archive.read_bytes()
    assert create_archive(spec, files, output, overwrite=False) == archive
    files[-1].write_bytes(files[-1].read_bytes().replace(b"0,1", b"0,9"))
    with pytest.raises(ValueError, match="--overwrite"):
        create_archive(spec, files, output, overwrite=False)
    assert archive.read_bytes() == original
    create_archive(spec, files, output, overwrite=True)
    with zipfile.ZipFile(archive) as rebuilt:
        assert rebuilt.read(member_name(spec, files[-1])) == files[-1].read_bytes()


@pytest.fixture
def passing_release_qc(tmp_path: Path) -> Namespace:
    input_path = tmp_path / "input.json"
    raw_path = tmp_path / "raw.json"
    smooth_path = tmp_path / "smooth.json"
    video_path = tmp_path / "video.json"
    input_path.write_text(
        json.dumps(
            {
                "passed": True,
                "counts": {
                    "all_mp4": 4904,
                    "full_av": 2452,
                    "full_av_song": 1012,
                    "full_av_speech": 1440,
                    "video_only": 2452,
                    "video_only_song": 1012,
                    "video_only_speech": 1440,
                },
            }
        ),
        encoding="utf-8",
    )
    raw_path.write_text(
        json.dumps(
            {
                "files_checked": 2452,
                "total_extracted_rows": 299854,
                "schema_mismatch_files": 0,
                "missing_required_column_files": 0,
                "input_path_missing_files": 0,
                "nonportable_input_reference_files": 0,
                "duplicate_frame_files": 0,
                "files_with_missing_values": 0,
                "total_missing_cells": 0,
                "infinite_numeric_cells": 0,
                "csv_decoded_frame_count_matches": 2452,
                "csv_decoded_frame_count_mismatches": 0,
                "invalid_frame_values": 0,
                "non_monotonic_frame_steps": 0,
                "missing_frame_gaps": 0,
            }
        ),
        encoding="utf-8",
    )
    smooth_path.write_text(
        json.dumps(
            {
                "available_file_count": 2452,
                "processed_count": 2400,
                "checkpoint_reused_count": 52,
            }
        ),
        encoding="utf-8",
    )
    video_path.write_text(
        json.dumps(
            {
                "passed": True,
                "checked_video_count": 17164,
                "status_counts": {"ok": 17164},
            }
        ),
        encoding="utf-8",
    )

    return Namespace(
        input_qc_summary=input_path,
        raw_qc_summary=raw_path,
        smoothing_qc_summary=smooth_path,
        video_qc_summary=video_path,
    )


def test_validate_qc_evidence_requires_all_release_gates(passing_release_qc: Namespace) -> None:
    args = passing_release_qc
    evidence = validate_qc_evidence(args)
    assert evidence["video_qc_summary"] == str(args.video_qc_summary.resolve())


def test_subset_requires_exact_inventory_and_decoded_qc(
    tmp_path: Path, passing_release_qc: Namespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.generate_felt_visualization_set import organized_output_paths

    monkeypatch.setattr("tools.release_metadata.WORKING_WIDTHS", {"01_raw_motion": 4, "02_smoothed_motion": 3})
    args = passing_release_qc
    stem = "01-01-01-01-01-01-18"
    relative = Path("speech", "Actor_18", stem + ".csv")
    args.raw_root = tmp_path / "raw"
    args.smoothed_root = tmp_path / "smooth"
    args.video_root = tmp_path / "video"
    for root in (args.raw_root, args.smoothed_root):
        path = root / relative
        path.parent.mkdir(parents=True)
        if root == args.raw_root:
            path.write_text(f",value,input,frame\n0,1,Actor_18/{stem}.mp4,0\n")
        else:
            path.write_text(f"frame,value,input\n0,1,Actor_18/{stem}.mp4\n")
    videos = organized_output_paths(relative, args.video_root)
    for video in videos.values():
        video.parent.mkdir(parents=True)
        video.write_bytes(b"video")

    def update(path: Path, **changes: object) -> None:
        data = json.loads(path.read_text())
        path.write_text(json.dumps({**data, **changes}))

    update(args.input_qc_summary, selected_stems=[stem])
    update(args.raw_qc_summary, files_checked=1, total_extracted_rows=1,
           csv_decoded_frame_count_matches=1)
    update(args.smoothing_qc_summary, available_file_count=1,
           processed_count=1, checkpoint_reused_count=0)
    update(args.video_qc_summary, checked_video_count=7, status_counts={"inventory_ok": 7})

    with pytest.raises(ValueError, match="selection"):
        validate_qc_evidence(args)  # full release cannot accept subset QC
    args.stem = [stem]
    with pytest.raises(ValueError, match="non-passing"):
        validate_qc_evidence(args)
    update(args.video_qc_summary, status_counts={"ok": 7})

    args.output_dir = tmp_path / "out"
    args.dry_run = args.overwrite = False
    monkeypatch.setattr(archives, "parse_args", lambda allow_subset: args)
    archives.main()
    manifest = json.loads((args.output_dir / "release_manifest.json").read_text())
    assert manifest["selected_stems"] == [stem]
    assert [r["file_count"] for r in manifest["archives"]] == [1, 1, 7]
    assert all(r["archive_name"].startswith("subset_") for r in manifest["archives"])

    for record in manifest["archives"][:2]:
        with zipfile.ZipFile(args.output_dir / record["archive_name"]) as z:
            payload = z.read(z.namelist()[0])
            assert b",Audiovisual,Speech,Neutral,Normal,S1,R1,A18,0.000000000," in payload
            assert record["source_total_bytes"] == len(payload)

    previous = {p: p.read_bytes() for p in args.output_dir.iterdir()}
    (args.smoothed_root / relative).write_text(f"frame,value,input\n0,9,Actor_18/{stem}.mp4\n")
    with pytest.raises(ValueError, match="--overwrite"):
        archives.main()
    assert {p: p.read_bytes() for p in args.output_dir.iterdir()} == previous
    args.overwrite = True
    archives.main()
    refreshed = json.loads((args.output_dir / "release_manifest.json").read_text())
    assert refreshed["archives"][0] == manifest["archives"][0]
    assert refreshed["archives"][2] == manifest["archives"][2]
    updated = refreshed["archives"][1]
    assert updated["content_manifest_sha256"] != manifest["archives"][1]["content_manifest_sha256"]
    assert updated["archive_sha256"] == sha256_file(args.output_dir / updated["archive_name"])

    video.rename(video.with_name("wrong.mp4"))
    with pytest.raises(ValueError, match="Missing subset video"):
        validate_qc_evidence(args)


def test_subset_archive_cli_keeps_release_separate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["5_package_release.py", "--stem", "01-01-01-01-01-01-18"])
    args = archives.parse_args(allow_subset=True)
    assert args.output_dir == archives.OUTPUT_DIR / "04_subset_archives"
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--output-dir", str(archives.RELEASE_ARCHIVE_DIR)])
    with pytest.raises(SystemExit):
        archives.parse_args(allow_subset=True)


def test_streamed_members_honor_requested_compression_level(tmp_path: Path) -> None:
    source = tmp_path / "source"
    make_sample_files(source)
    for path in source.rglob("*.csv"):
        path.write_bytes(b"frame,value\n0,123456789\n" * 5000)
    spec = sample_spec(source)
    files = collect_files(spec)
    uncompressed = create_archive(
        replace(spec, archive_name="level0.zip", compresslevel=0),
        files, tmp_path / "out", overwrite=False,
    )
    compressed = create_archive(
        replace(spec, archive_name="level9.zip", compresslevel=9),
        files, tmp_path / "out", overwrite=False,
    )
    assert compressed.stat().st_size < uncompressed.stat().st_size / 10


def test_qc_bundle_rejects_mismatched_subset_metadata(tmp_path: Path) -> None:
    from tools.package_paper_qc import package

    for folder in ("logs", "qc", "04_subset_archives"):
        (tmp_path / folder).mkdir()
    (tmp_path / "logs/release_timing.json").write_text(
        '{"completed": true, "stages": [], "selected_stems": ["01-01-01-01-01-01-18"]}'
    )
    (tmp_path / "qc/ravdess_input_summary.json").write_text(
        '{"selected_stems": ["01-01-01-01-01-01-18"]}'
    )
    (tmp_path / "04_subset_archives/release_manifest.json").write_text(
        '{"selected_stems": ["01-01-01-01-01-01-01"]}'
    )
    with pytest.raises(ValueError, match="selection"):
        package(tmp_path)
    assert not (tmp_path / "04_release_archives").exists()
