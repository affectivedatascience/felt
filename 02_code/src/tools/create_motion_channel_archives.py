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
    build_archive_specs,
    collect_files,
    create_archive,
    parse_args,
    sha256_file,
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
    records = []
    for spec, files in inventories:
        print(f"Building {spec.archive_name}", flush=True)
        archive = create_archive(spec, files, args.output_dir, overwrite=args.overwrite)
        records.append(
            {
                "archive_name": archive.name,
                "file_count": len(files),
                "compression": f"deflate-{spec.compresslevel}",
                "archive_sha256": sha256_file(archive),
                "archive_size_bytes": archive.stat().st_size,
            }
        )
        print(f"Verified {archive}", flush=True)
    (args.output_dir / "motion_channel_manifest.json").write_text(
        json.dumps(records, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "motion_channel_SHA256SUMS.txt").write_text(
        "".join(f"{r['archive_sha256']}  {r['archive_name']}\n" for r in records),
        encoding="ascii",
    )


if __name__ == "__main__":
    main()
