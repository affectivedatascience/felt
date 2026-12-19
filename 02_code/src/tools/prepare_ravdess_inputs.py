"""Download, safely extract, and validate the RAVDESS videos used by FELT v2."""

from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from tools.download_ravdess_archives import (
    build_download_tasks,
    download_file,
)
from tools.validate_ravdess_inputs import validate_inputs
from utils.felt_paths import (
    DATA_DIR,
    FULL_AV_MODALITY,
    INPUT_DIR,
    OUTPUT_DIR,
    VIDEO_ONLY_MODALITY,
    actor_name,
    parse_ravdess_stem,
)

DEFAULT_DOWNLOAD_DIR = DATA_DIR / "00_downloads" / "ravdess"
ALLOWED_MODALITIES = {FULL_AV_MODALITY, VIDEO_ONLY_MODALITY}
EXPECTED_FILES_PER_ARCHIVE = {"Speech": 120, "Song": 88}


@dataclass(frozen=True)
class ArchiveSpec:
    """Expected identity and contents of one RAVDESS video archive."""

    actor_id: int
    channel_name: str
    channel_code: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=DEFAULT_DOWNLOAD_DIR,
        help="Directory in which the downloaded ZIP archives are stored.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=INPUT_DIR,
        help="Destination containing Actor_XX directories (default: FELT input root).",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Extract archives already in --download-dir without downloading.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing input file when its content differs.",
    )
    return parser.parse_args()


def archive_spec(archive_path: Path) -> ArchiveSpec:
    """Parse the expected actor and vocal channel from an archive filename."""
    parts = archive_path.stem.split("_")
    if len(parts) != 4 or parts[:2] != ["Video", "Speech"] and parts[:2] != [
        "Video",
        "Song",
    ]:
        raise ValueError(f"Unexpected RAVDESS archive name: {archive_path.name}")

    channel_name = parts[1]
    if parts[2] != "Actor" or not parts[3].isdigit():
        raise ValueError(f"Unexpected RAVDESS archive name: {archive_path.name}")
    actor_id = int(parts[3])
    if actor_id not in range(1, 25):
        raise ValueError(f"Unexpected actor in archive name: {archive_path.name}")
    return ArchiveSpec(
        actor_id=actor_id,
        channel_name=channel_name,
        channel_code="01" if channel_name == "Speech" else "02",
    )


def validated_members(
    archive: zipfile.ZipFile,
    archive_path: Path,
) -> list[tuple[zipfile.ZipInfo, Path]]:
    """Validate archive layout and return safe destination-relative members."""
    spec = archive_spec(archive_path)
    expected_actor = actor_name(spec.actor_id)
    members: list[tuple[zipfile.ZipInfo, Path]] = []
    seen: set[str] = set()

    for info in archive.infolist():
        if info.is_dir():
            continue
        member = PurePosixPath(info.filename.replace("\\", "/"))
        if member.is_absolute() or ".." in member.parts or len(member.parts) != 2:
            raise ValueError(
                f"Unsafe or unexpected member path in {archive_path.name}: {info.filename}"
            )
        if member.parts[0] != expected_actor or member.suffix.lower() != ".mp4":
            raise ValueError(
                f"Unexpected member in {archive_path.name}: {info.filename}"
            )

        code = parse_ravdess_stem(member.name)
        if (
            code.actor != spec.actor_id
            or code.vocal_channel != spec.channel_code
            or code.modality not in ALLOWED_MODALITIES
        ):
            raise ValueError(
                f"Member does not match archive identity in {archive_path.name}: "
                f"{info.filename}"
            )
        normalized = member.as_posix().lower()
        if normalized in seen:
            raise ValueError(f"Duplicate member in {archive_path.name}: {info.filename}")
        seen.add(normalized)
        members.append((info, Path(*member.parts)))

    expected_count = EXPECTED_FILES_PER_ARCHIVE[spec.channel_name]
    if len(members) != expected_count:
        raise ValueError(
            f"Unexpected file count in {archive_path.name}: "
            f"found {len(members)}, expected {expected_count}"
        )
    return members


def file_crc32(path: Path) -> int:
    """Return the ZIP-compatible CRC-32 of a local file."""
    checksum = 0
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            checksum = zlib.crc32(chunk, checksum)
    return checksum & 0xFFFFFFFF


def extract_archive(archive_path: Path, input_dir: Path, *, overwrite: bool) -> tuple[int, int]:
    """Validate and safely merge one archive into the FELT input directory."""
    if not archive_path.is_file():
        raise FileNotFoundError(f"RAVDESS archive not found: {archive_path}")

    extracted = 0
    skipped = 0
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = validated_members(archive, archive_path)
            for info, relative_path in members:
                destination = input_dir / relative_path
                if destination.exists():
                    matches = (
                        destination.is_file()
                        and destination.stat().st_size == info.file_size
                        and file_crc32(destination) == info.CRC
                    )
                    if matches:
                        skipped += 1
                        continue
                    if not overwrite:
                        raise FileExistsError(
                            f"Existing input differs from archive: {destination}. "
                            "Use --overwrite to replace it."
                        )

                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_suffix(destination.suffix + ".part")
                try:
                    with archive.open(info) as source, temporary.open("wb") as target:
                        shutil.copyfileobj(source, target, length=1024 * 1024)
                    temporary.replace(destination)
                except Exception:
                    temporary.unlink(missing_ok=True)
                    raise
                extracted += 1
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Invalid ZIP archive: {archive_path}") from exc
    return extracted, skipped


def main() -> None:
    args = parse_args()
    download_dir = args.download_dir.resolve()
    input_dir = args.input_dir.resolve()
    tasks = build_download_tasks()

    total_extracted = 0
    total_skipped = 0
    for index, (url, default_path) in enumerate(tasks, start=1):
        archive_path = download_dir / default_path.name
        print(f"[{index}/{len(tasks)}] Preparing {archive_path.name}")
        if not args.skip_download:
            download_file(url, archive_path)
        extracted, skipped = extract_archive(
            archive_path,
            input_dir,
            overwrite=args.overwrite,
        )
        total_extracted += extracted
        total_skipped += skipped
        print(f"    extracted: {extracted}; already present: {skipped}")

    print(
        f"RAVDESS input preparation complete: {total_extracted} extracted, "
        f"{total_skipped} already present under {input_dir}"
    )
    print("Validating the complete RAVDESS input inventory...")
    validate_inputs(
        input_dir,
        OUTPUT_DIR / "qc" / "ravdess_input_summary.json",
        OUTPUT_DIR / "qc" / "ravdess_input_manifest.csv",
    )
    print("RAVDESS inputs are validated and ready for FELT v2 extraction.")


if __name__ == "__main__":
    main()
