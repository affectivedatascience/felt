"""Create separate speech/song release archives for raw and smoothed CSVs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from tools.create_release_archives import (
    ArchiveSpec,
    archive_directory,
    build_archive_specs,
    check_motion_frames,
    collect_files,
    export_motion_files,
    parse_args,
    stage_release,
    validate_qc_evidence,
)


def main() -> None:
    args = parse_args()
    validate_qc_evidence(args)
    inventories = []
    for base in build_archive_specs(args)[:2]:
        component = base.archive_name.removesuffix(".zip").split("_", 1)[1]
        for channel, count, code in (("speech", 1440, "01"), ("song", 1012, "02")):
            spec = ArchiveSpec(
                f"{component}_{channel}.zip",
                base.source_root / channel,
                f"{base.member_root}/{channel}",
                base.suffix,
                count,
                base.compression,
                base.compresslevel,
            )
            files = collect_files(spec)
            for path in files:
                codes = path.stem.split("-")
                if len(codes) != 7 or codes[1] != code:
                    raise ValueError(f"Incorrect RAVDESS channel: {path}")
            inventories.append((spec, files))
            print(
                f"{spec.archive_name}: {len(files)} CSVs, DEFLATE level {spec.compresslevel}",
                flush=True,
            )
    if args.dry_run:
        return
    with stage_release(args.output_dir) as staging:
        records = []
        trial_counts = {"01_raw_motion": {}, "02_smoothed_motion": {}}
        for spec, files in inventories:
            print(f"Building {spec.archive_name}", flush=True)
            target = archive_directory(spec, args.output_dir, staging, overwrite=args.overwrite)
            record, frames = export_motion_files(spec, files, target, overwrite=args.overwrite)
            trial_counts[spec.member_root.split("/")[0]].update(frames)
            records.append(record)
            print(f"Verified {spec.archive_name}", flush=True)
        check_motion_frames(
            trial_counts["01_raw_motion"], trial_counts["02_smoothed_motion"], full=False
        )
        (staging / "motion_channel_manifest.json").write_text(
            json.dumps(records, indent=2) + "\n", encoding="utf-8"
        )
        (staging / "motion_channel_SHA256SUMS.txt").write_text(
            "".join(f"{r['archive_sha256']}  {r['archive_name']}\n" for r in records),
            encoding="ascii",
        )


if __name__ == "__main__":
    main()
