"""Build and verify the three canonical FELT v2 release archives."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import uuid
import zipfile
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from tools.release_metadata import enrich_motion_csv
from tools.validate_ravdess_inputs import EXPECTED_COUNTS
from utils.felt_paths import (
    OUTPUT_DIR,
    RAW_MOTION_DIR,
    RELEASE_ARCHIVE_DIR,
    SMOOTHED_MOTION_DIR,
    SMOOTHED_VIDEO_DIR,
    actor_name,
    parse_ravdess_stem,
    should_process_full_av_speech_song,
    vocal_channel_folder,
)

RELEASE_SCHEMA_VERSION = 1
TRIAL_COUNT = EXPECTED_COUNTS["full_av"]
FRAME_COUNT = 299854
VIEWS_PER_TRIAL = 7
FIXED_ZIP_TIMESTAMP = (1980, 1, 1, 0, 0, 0)
CANONICAL_VIDEO_ROOT = SMOOTHED_VIDEO_DIR / "felt_visualization_set"


@dataclass(frozen=True)
class ArchiveSpec:
    """One canonical archive and its required source inventory."""

    archive_name: str
    source_root: Path
    member_root: str
    suffix: str
    expected_file_count: int
    compression: int
    compresslevel: int | None


def parse_args(*, allow_subset: bool = False) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=RAW_MOTION_DIR)
    parser.add_argument("--smoothed-root", type=Path, default=SMOOTHED_MOTION_DIR)
    parser.add_argument("--video-root", type=Path, default=CANONICAL_VIDEO_ROOT)
    parser.add_argument("--output-dir", type=Path)
    if allow_subset:
        parser.add_argument(
            "--stem", action="append", default=[],
            help="Package a verified test subset. Repeat for each selected trial.",
        )
    parser.add_argument(
        "--input-qc-summary",
        type=Path,
        default=OUTPUT_DIR / "qc" / "ravdess_input_summary.json",
    )
    parser.add_argument(
        "--raw-qc-summary",
        type=Path,
        default=OUTPUT_DIR / "qc" / "pyfeat_v2_post_correction" / "qc_summary.json",
    )
    parser.add_argument(
        "--smoothing-qc-summary",
        type=Path,
        default=OUTPUT_DIR / "qc" / "challis_smoothing" / "smoothing_run_manifest.json",
    )
    parser.add_argument(
        "--video-qc-summary",
        type=Path,
        default=OUTPUT_DIR / "qc" / "visualization_outputs_summary.json",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate source inventories without hashing or writing archives.",
    )
    args = parser.parse_args()
    if allow_subset and args.stem:
        args.stem = sorted(set(args.stem))
        args.output_dir = args.output_dir or OUTPUT_DIR / "04_subset_archives"
        if args.output_dir.resolve() == RELEASE_ARCHIVE_DIR.resolve():
            parser.error("Keep test subsets outside the full release directory.")
    else:
        args.output_dir = args.output_dir or RELEASE_ARCHIVE_DIR
    return args


def build_archive_specs(args: argparse.Namespace) -> tuple[ArchiveSpec, ...]:
    """Return archive specifications for a full release or explicit test subset."""
    stems = getattr(args, "stem", ())
    trials = len(stems) or TRIAL_COUNT
    prefix = "subset_" if stems else ""
    return (
        ArchiveSpec(
            prefix + "01_raw_motion.zip",
            args.raw_root.resolve(),
            "01_raw_motion",
            ".csv",
            trials,
            zipfile.ZIP_DEFLATED,
            9,
        ),
        ArchiveSpec(
            prefix + "02_smoothed_motion.zip",
            args.smoothed_root.resolve(),
            "02_smoothed_motion",
            ".csv",
            trials,
            zipfile.ZIP_DEFLATED,
            9,
        ),
        ArchiveSpec(
            prefix + "03_smoothed_video.zip",
            args.video_root.resolve(),
            "03_smoothed_video/felt_visualization_set",
            ".mp4",
            trials * VIEWS_PER_TRIAL,
            zipfile.ZIP_STORED,
            None,
        ),
    )


def collect_files(spec: ArchiveSpec) -> list[Path]:
    """Collect and validate one archive's deterministic source inventory."""
    if not spec.source_root.is_dir():
        raise FileNotFoundError(f"Source root not found: {spec.source_root}")
    files = sorted(
        (
            path
            for path in spec.source_root.rglob(f"*{spec.suffix}")
            if path.is_file()
        ),
        key=lambda path: path.relative_to(spec.source_root).as_posix(),
    )
    if len(files) != spec.expected_file_count:
        raise ValueError(
            f"{spec.archive_name}: found {len(files)} {spec.suffix} files; "
            f"expected {spec.expected_file_count}."
        )
    empty = [path for path in files if path.stat().st_size == 0]
    if empty:
        raise ValueError(
            f"{spec.archive_name}: found {len(empty)} empty files; first is {empty[0]}"
        )
    return files


def load_json(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read required JSON file: {path}") from exc
    if not isinstance(payload, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return payload


def verify_subset(args: argparse.Namespace) -> int:
    """Check the exact selected products in addition to the inventory counts."""
    from tools.generate_felt_visualization_set import organized_output_paths
    from tools.qc_visualization_outputs import count_csv_rows

    rows = 0
    for stem in args.stem:
        if not re.fullmatch(r"[0-9]{2}(?:-[0-9]{2}){6}", stem):
            raise ValueError(f"Invalid RAVDESS filename stem: {stem}")
        code = parse_ravdess_stem(stem)
        if not should_process_full_av_speech_song(code):
            raise ValueError(f"Not a FELT trial: {stem}")
        relative = Path(vocal_channel_folder(code), actor_name(code.actor), f"{stem}.csv")
        smoothed = args.smoothed_root / relative
        frames = count_csv_rows(args.raw_root / relative)
        if count_csv_rows(smoothed) != frames:
            raise ValueError(f"Smoothed frame count differs for {stem}")
        for video in organized_output_paths(smoothed, args.video_root).values():
            if not video.is_file():
                raise ValueError(f"Missing subset video: {video}")
        rows += frames
    return rows


def validate_qc_evidence(args: argparse.Namespace) -> dict[str, str]:
    """Require passing raw, smoothing, and decoded-video release gates."""
    input_path = args.input_qc_summary.resolve()
    raw_path = args.raw_qc_summary.resolve()
    smoothing_path = args.smoothing_qc_summary.resolve()
    video_path = args.video_qc_summary.resolve()
    inputs = load_json(input_path)
    raw = load_json(raw_path)
    smoothing = load_json(smoothing_path)
    video = load_json(video_path)

    if inputs.get("passed") is not True or inputs.get("counts") != EXPECTED_COUNTS:
        raise ValueError("RAVDESS input QC did not pass the exact source contract.")
    stems = getattr(args, "stem", [])
    if inputs.get("selected_stems", []) != stems:
        raise ValueError("Requested trial selection differs from RAVDESS input QC.")
    trials = len(stems) or TRIAL_COUNT
    videos = trials * VIEWS_PER_TRIAL
    raw_expected = {
        "files_checked": trials,
        "total_extracted_rows": verify_subset(args) if stems else FRAME_COUNT,
        "schema_mismatch_files": 0,
        "missing_required_column_files": 0,
        "input_path_missing_files": 0,
        "nonportable_input_reference_files": 0,
        "duplicate_frame_files": 0,
        "files_with_missing_values": 0,
        "total_missing_cells": 0,
        "infinite_numeric_cells": 0,
        "csv_decoded_frame_count_matches": trials,
        "csv_decoded_frame_count_mismatches": 0,
        "invalid_frame_values": 0,
        "non_monotonic_frame_steps": 0,
        "missing_frame_gaps": 0,
    }
    raw_mismatches = [
        f"{key}={raw.get(key)!r}, expected {expected!r}"
        for key, expected in raw_expected.items()
        if raw.get(key) != expected
    ]
    if raw_mismatches:
        raise ValueError("Raw QC failed: " + "; ".join(raw_mismatches))

    if smoothing.get("available_file_count") != trials:
        raise ValueError(f"Smoothing QC does not cover {trials:,} available files.")
    completed = int(smoothing.get("processed_count", 0)) + int(
        smoothing.get("checkpoint_reused_count", 0)
    )
    if completed != trials:
        raise ValueError(f"Smoothing QC covers {completed} completed files, expected {trials:,}.")

    if video.get("passed") is not True:
        raise ValueError("Decoded-video QC did not pass.")
    if video.get("checked_video_count") != videos:
        raise ValueError(f"Decoded-video QC does not cover {videos:,} files.")
    if video.get("status_counts") != {"ok": videos}:
        raise ValueError("Decoded-video QC contains non-passing statuses.")

    return {
        "input_qc_summary": str(input_path),
        "raw_qc_summary": str(raw_path),
        "smoothing_qc_summary": str(smoothing_path),
        "video_qc_summary": str(video_path),
    }


def member_name(spec: ArchiveSpec, source_path: Path) -> str:
    """Return a portable POSIX member path rooted in the dataset component."""
    relative = source_path.resolve().relative_to(spec.source_root).as_posix()
    return f"{spec.member_root}/{relative}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def content_manifest_digest(spec: ArchiveSpec, files: list[Path]) -> str:
    """Hash ordered archive member names and source-file content digests."""
    return _manifest_digest((member_name(spec, path), sha256_file(path)) for path in files)


def _manifest_digest(entries: Iterable[tuple[str, str]]) -> str:
    digest = hashlib.sha256()
    for name, checksum in entries:
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(checksum.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _zip_info(name: str, compression: int) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=FIXED_ZIP_TIMESTAMP)
    info.compress_type = compression
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    return info


def create_archive(
    spec: ArchiveSpec,
    files: list[Path],
    output_dir: Path,
    *,
    overwrite: bool,
) -> Path:
    """Build or reuse a source-verified ZIP for standalone and channel exports."""
    path, _ = _create_verified_archive(spec, files, output_dir, overwrite=overwrite)
    return path


def _create_verified_archive(
    spec: ArchiveSpec,
    files: list[Path],
    output_dir: Path,
    *,
    overwrite: bool,
) -> tuple[Path, str]:
    """Return the ZIP and the payload digest checked against the source files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    archive_path = output_dir / spec.archive_name
    expected_members = [member_name(spec, path) for path in files]

    def checked_digest(path: Path) -> str:
        digest = verify_archive(path, expected_members)
        if digest != content_manifest_digest(spec, files):
            raise ValueError(
                f"{path}: ZIP contents differ from source files. "
                "Check the source files and rebuild with --overwrite."
            )
        return digest

    if archive_path.exists() and not overwrite:
        return archive_path, checked_digest(archive_path)

    temporary = output_dir / f".{spec.archive_name}.{uuid.uuid4().hex}.tmp"
    try:
        kwargs = {
            "file": temporary,
            "mode": "w",
            "compression": spec.compression,
            "allowZip64": True,
        }
        if spec.compresslevel is not None:
            kwargs["compresslevel"] = spec.compresslevel
        with zipfile.ZipFile(**kwargs) as archive:
            for index, source_path in enumerate(files, start=1):
                info = _zip_info(member_name(spec, source_path), spec.compression)
                info._compresslevel = spec.compresslevel
                with source_path.open("rb") as source, archive.open(info, "w") as target:
                    shutil.copyfileobj(source, target, length=1024 * 1024)
                if index == 1 or index % 500 == 0 or index == len(files):
                    print(f"  [{index}/{len(files)}] {info.filename}")
        digest = checked_digest(temporary)
        os.replace(temporary, archive_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return archive_path, digest


def verify_archive(archive_path: Path, expected_members: list[str]) -> str:
    """Verify member names, sizes and CRCs, returning the actual payload digest."""
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = archive.infolist()
            names = [member.filename for member in members]
            if names != expected_members:
                raise ValueError(
                    f"{archive_path}: member inventory or ordering differs from source."
                )
            empty = [member.filename for member in members if member.file_size == 0]
            if empty:
                raise ValueError(f"{archive_path}: empty member {empty[0]}")
            # Reading to EOF checks the ZIP CRC in the same pass as SHA-256.
            entries = []
            for member in members:
                with archive.open(member) as stream:
                    entries.append((member.filename, hashlib.file_digest(stream, "sha256").hexdigest()))
            return _manifest_digest(entries)
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Invalid ZIP archive: {archive_path}") from exc


def archive_record(path: Path, member_root: str, digest: str) -> dict[str, object]:
    """Describe the published payload, including any export-only columns."""
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        size = sum(m.file_size for m in members)
        compression = "deflate-9" if members[0].compress_type == zipfile.ZIP_DEFLATED else "stored"
    return {
        "archive_name": path.name,
        "archive_sha256": sha256_file(path),
        "archive_size_bytes": path.stat().st_size,
        "compression": compression,
        "content_manifest_algorithm": "sha256(member_path,NUL,file_sha256,newline)",
        "content_manifest_sha256": digest,
        "file_count": len(members),
        "member_root": member_root,
        "source_total_bytes": size,
    }


def build_motion_archive(
    path: Path, member_root: str, names: list[str], read: Callable[[str], bytes],
    *, overwrite: bool = False,
) -> tuple[dict[str, object], dict[str, int]]:
    """Export either working files or a verified earlier ZIP, one trial at a time."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    reuse = path.exists() and not overwrite
    frames: dict[str, int] = {}
    entries = []
    try:
        writer = nullcontext(None) if reuse else zipfile.ZipFile(temporary, "x")
        with writer as archive:
            for i, name in enumerate(names, 1):
                stem = Path(name).stem
                if stem in frames or not name.startswith(member_root + "/"):
                    raise ValueError(f"Duplicate trial or incorrect component: {name}")
                data, frames[stem] = enrich_motion_csv(name, read(name))
                entries.append((name, hashlib.sha256(data).hexdigest()))
                if archive is not None:
                    archive.writestr(_zip_info(name, zipfile.ZIP_DEFLATED), data, compresslevel=9)
                if i == 1 or i % 100 == 0 or i == len(names):
                    print(f"{path.name} [{i}/{len(names)}] {name}", flush=True)
        digest = verify_archive(path if reuse else temporary, names)
        if digest != _manifest_digest(entries):
            raise ValueError(f"{path}: exported CSVs differ from expected data. Rebuild with --overwrite.")
        if not reuse:
            os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return archive_record(path, member_root, digest), frames


def export_motion_files(
    spec: ArchiveSpec, files: list[Path], output_dir: Path, *, overwrite: bool
) -> tuple[dict[str, object], dict[str, int]]:
    sources = {member_name(spec, file): file for file in files}
    return build_motion_archive(
        output_dir / spec.archive_name, spec.member_root, list(sources),
        lambda name: sources[name].read_bytes(), overwrite=overwrite,
    )


def check_motion_frames(
    raw: dict[str, int], smoothed: dict[str, int], *, full: bool,
) -> None:
    if raw != smoothed:
        raise ValueError("Raw and smoothed trial inventories or frame counts differ.")
    if full and (len(raw) != TRIAL_COUNT or sum(raw.values()) != FRAME_COUNT):
        raise ValueError("Expected 2,452 trials and 299,854 frames per motion archive.")


@contextmanager
def stage_release(output: Path) -> Iterator[Path]:
    """Protect an earlier release from failed builds and validation errors."""
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output, prefix=".felt-stage-") as directory:
        staging = Path(directory)
        yield staging
        # Publish only after every archive and the paired trial counts pass.
        for path in sorted(staging.iterdir(), key=lambda p: p.suffix != ".zip"):
            os.replace(path, output / path.name)


def archive_directory(
    spec: ArchiveSpec, output: Path, staging: Path, *, overwrite: bool,
) -> Path:
    """Check any reusable archive in place and build new ones in staging."""
    if not overwrite and (output / spec.archive_name).exists():
        return output
    return staging


def write_release_metadata(
    output_dir: Path,
    records: list[dict[str, object]],
    stems: list[str] | None = None,
) -> None:
    """Write a stable release manifest and standard checksum file."""
    manifest = {
        "schema_version": RELEASE_SCHEMA_VERSION,
        "dataset": "FELT v2",
        "archive_count": len(records),
        "archives": records,
    }
    if stems:
        manifest["dataset"] = "FELT v2 test subset"
        manifest["selected_stems"] = stems
    manifest_path = output_dir / "release_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    checksum_lines = [
        f"{record['archive_sha256']}  {record['archive_name']}" for record in records
    ]
    (output_dir / "SHA256SUMS.txt").write_text(
        "\n".join(checksum_lines) + "\n",
        encoding="ascii",
    )


def main() -> None:
    args = parse_args(allow_subset=True)
    evidence = validate_qc_evidence(args)
    specs = build_archive_specs(args)
    inventories = [(spec, collect_files(spec)) for spec in specs]
    for spec, files in inventories:
        total_bytes = sum(path.stat().st_size for path in files)
        print(
            f"{spec.archive_name}: {len(files)} files, "
            f"{total_bytes / (1024**3):.2f} GiB"
        )
    if args.dry_run:
        print("Release QC evidence and inventory valid; no archives written.")
        return

    output_dir = args.output_dir.resolve()
    with stage_release(output_dir) as staging:
        records = []
        frame_counts = []
        for spec, files in inventories[:2]:
            print(f"Building {spec.archive_name}")
            target = archive_directory(spec, output_dir, staging, overwrite=args.overwrite)
            record, counts = export_motion_files(spec, files, target, overwrite=args.overwrite)
            frame_counts.append(counts)
            records.append(record)
            print(f"Verified {spec.archive_name}")
        check_motion_frames(*frame_counts, full=not args.stem)

        video, files = inventories[2]
        print(f"Building {video.archive_name}")
        target = archive_directory(video, output_dir, staging, overwrite=args.overwrite)
        path, digest = _create_verified_archive(video, files, target, overwrite=args.overwrite)
        records.append(archive_record(path, video.member_root, digest))
        print(f"Verified {video.archive_name}")
        write_release_metadata(staging, records, args.stem)
        (staging / "qc_evidence_paths.json").write_text(
            json.dumps(evidence, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(f"Release metadata: {output_dir / 'release_manifest.json'}")
    print(f"Checksums: {output_dir / 'SHA256SUMS.txt'}")


if __name__ == "__main__":
    main()
