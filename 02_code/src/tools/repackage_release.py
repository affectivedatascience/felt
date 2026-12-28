"""Export a separate metadata-enriched release from verified, pre-metadata ZIPs."""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from tools.create_release_archives import (
    TRIAL_COUNT,
    VIEWS_PER_TRIAL,
    archive_record,
    build_motion_archive,
    check_motion_frames,
    load_json,
    sha256_file,
    verify_archive,
    write_release_metadata,
)

MOTION = ("01_raw_motion", "02_smoothed_motion")
VIDEO = "03_smoothed_video"


def verify_source(source: Path) -> None:
    """Require the complete previous release and both independent checksum records."""
    manifest = load_json(source / "release_manifest.json")
    checksums = (source / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines()
    names = [f"{root}.zip" for root in (*MOTION, VIDEO)]
    records = manifest["archives"]
    if (
        manifest.get("selected_stems")
        or manifest["archive_count"] != len(names)
        or [record["archive_name"] for record in records] != names
        or len(checksums) != len(names)
    ):
        raise ValueError("Expected a complete three-archive FELT release.")
    for name, record in zip(names, records, strict=True):
        path = source / name
        count = TRIAL_COUNT * (VIEWS_PER_TRIAL if name == VIDEO + ".zip" else 1)
        with zipfile.ZipFile(path) as z:
            members = z.namelist()
        if (
            len(set(members)) != count
            or len(members) != count
            or record["file_count"] != count
            or record["archive_size_bytes"] != path.stat().st_size
        ):
            raise ValueError(f"Invalid source inventory: {name}")
        digest = sha256_file(path)
        if record["archive_sha256"] != digest or f"{digest}  {name}" not in checksums:
            raise ValueError(f"Source checksum mismatch: {name}")
        print(f"Verified source {name}", flush=True)


def repackage(source: Path, output: Path) -> None:
    """Never extract members or write into an existing release directory."""
    source, output = source.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(source):
        raise ValueError("Choose a new output directory outside the original archive directory.")
    verify_source(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".felt-repack-") as temp:
        staging = Path(temp) / "archives"
        staging.mkdir()

        def convert(component: str) -> tuple[dict[str, object], dict[str, int]]:
            name = component + ".zip"
            with zipfile.ZipFile(source / name) as original:
                return build_motion_archive(
                    staging / name,
                    component,
                    original.namelist(),
                    original.read,
                )

        # Compress the two independent archives simultaneously, retaining one
        # trial per worker. The stored video archive can be copied unchanged.
        with ThreadPoolExecutor(max_workers=2) as pool:
            raw, smooth = pool.map(convert, MOTION)
        check_motion_frames(raw[1], smooth[1], full=True)
        video = staging / (VIDEO + ".zip")
        shutil.copyfile(source / video.name, video)
        with zipfile.ZipFile(video) as z:
            digest = verify_archive(video, z.namelist())
        video_record = archive_record(video, VIDEO + "/felt_visualization_set", digest)
        if video_record != load_json(source / "release_manifest.json")["archives"][2]:
            raise ValueError("Video copy differs from verified release.")
        write_release_metadata(staging, [raw[0], smooth[0], video_record])
        staging.rename(output)
    print(f"Verified {len(raw[1])} trial pairs, {sum(raw[1].values())} frames per archive.")
    print(f"Review release: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, type=Path, help="Original release archives")
    parser.add_argument("--output-dir", required=True, type=Path, help="New review directory")
    args = parser.parse_args()
    repackage(args.source_dir, args.output_dir)


if __name__ == "__main__":
    main()
