"""Report raw landmark/mesh x/y coordinates outside each row's frame bounds.

These are diagnostics, not extraction failures. Bounds are inclusive [0, width]
and [0, height], matching the existing QC overview. Mesh z is not a pixel axis.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from utils.felt_paths import OUTPUT_DIR, RAW_MOTION_DIR

FAMILIES = {
    "68-point landmarks": [f"{axis}_{i}" for axis in "xy" for i in range(68)],
    "Face mesh x/y": [f"mesh_{axis}_{i}" for axis in "xy" for i in range(478)],
}
REQUIRED_COLUMNS = [
    "frame", "approx_time", "FrameWidth", "FrameHeight",
    *[column for columns in FAMILIES.values() for column in columns],
]
DETAIL_COLUMNS = [
    "relative_csv_path", "frame", "approx_time", "family", "column", "axis",
    "value", "lower_bound", "upper_bound", "excess_pixels",
]


def check_coordinates(
    frame: pd.DataFrame, relative_path: str,
) -> tuple[list[dict[str, object]], pd.DataFrame]:
    """Return per-family counts and one record per finite out-of-frame cell.

    Missing/nonnumeric/infinite coordinates are counted separately. Missing
    columns and invalid frame dimensions raise rather than producing a pass.
    """
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"{relative_path}: missing required columns: {missing}")
    dimensions = frame[["FrameWidth", "FrameHeight"]].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=float)
    if not (np.isfinite(dimensions) & (dimensions > 0)).all():
        raise ValueError(f"{relative_path}: frame dimensions must be finite and positive")

    summaries = []
    details = []
    for family, columns in FAMILIES.items():
        values = frame[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        axes = ["x" if column.startswith(("x_", "mesh_x_")) else "y" for column in columns]
        bounds = dimensions[:, [0 if axis == "x" else 1 for axis in axes]]
        finite = np.isfinite(values)
        below = finite & (values < 0)
        above = finite & (values > bounds)
        flagged = below | above
        summaries.append({
            "relative_csv_path": relative_path,
            "family": family,
            "cells": values.size,
            "invalid_cells": int((~finite).sum()),
            "below": int(below.sum()),
            "above": int(above.sum()),
            "flagged_cells": int(flagged.sum()),
            "frames": len(frame),
            "flagged_frames": int(flagged.any(axis=1).sum()),
        })
        row_indices, column_indices = np.nonzero(flagged)
        for row, col in zip(row_indices, column_indices):
            value = values[row, col]
            bound = bounds[row, col]
            details.append({
                "relative_csv_path": relative_path,
                "frame": frame.iloc[row]["frame"],
                "approx_time": frame.iloc[row]["approx_time"],
                "family": family,
                "column": columns[col],
                "axis": axes[col],
                "value": value,
                "lower_bound": 0,
                "upper_bound": bound,
                "excess_pixels": float(max(-value, value - bound)),
            })
    return summaries, pd.DataFrame(details, columns=DETAIL_COLUMNS)


def flagged_files(details: pd.DataFrame, summaries: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "relative_csv_path", "total_frames", "flagged_frames", "landmark_68_cells",
        "mesh_xy_cells", "first_flagged_frame", "last_flagged_frame",
        "max_excess_pixels", "flagged_columns", "flagged_frame_ids",
    ]
    rows = []
    totals = summaries.groupby("relative_csv_path")["frames"].first()
    for path, group in details.groupby("relative_csv_path", sort=True):
        frames = sorted(group["frame"].unique())
        rows.append({
            "relative_csv_path": path,
            "total_frames": int(totals.loc[path]),
            "flagged_frames": len(frames),
            "landmark_68_cells": int(group["family"].eq("68-point landmarks").sum()),
            "mesh_xy_cells": int(group["family"].eq("Face mesh x/y").sum()),
            "first_flagged_frame": min(frames),
            "last_flagged_frame": max(frames),
            "max_excess_pixels": group["excess_pixels"].max(),
            "flagged_columns": ";".join(sorted(group["column"].unique())),
            "flagged_frame_ids": ";".join(str(value) for value in frames),
        })
    return pd.DataFrame(rows, columns=columns)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-root", type=Path, default=RAW_MOTION_DIR)
    parser.add_argument("--qc-dir", type=Path, default=OUTPUT_DIR / "qc" / "raw_motion_report")
    parser.add_argument("--limit", type=int, help="Process only the first N sorted CSVs.")
    parser.add_argument("--progress-every", type=int, default=100)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.progress_every < 1:
        parser.error("--progress-every must be at least 1")
    paths = sorted(args.csv_root.rglob("*.csv"))
    if args.limit is not None:
        paths = paths[:args.limit]
    if not paths:
        parser.error(f"No CSV files found under {args.csv_root}")

    summaries = []
    args.qc_dir.mkdir(parents=True, exist_ok=True)
    # Stream coordinate records; keep only compact per-file summaries in memory.
    with (args.qc_dir / "out_of_frame_coordinates.csv").open("w", encoding="utf-8", newline="") as output:
        pd.DataFrame(columns=DETAIL_COLUMNS).to_csv(output, index=False, lineterminator="\n")
        affected = []
        for index, path in enumerate(paths, 1):
            frame = pd.read_csv(path, usecols=lambda col: col in REQUIRED_COLUMNS, low_memory=False)
            rows, details = check_coordinates(frame, path.relative_to(args.csv_root).as_posix())
            summaries.extend(rows)
            details.sort_values(["frame", "family", "column"], kind="stable").to_csv(
                output, index=False, header=False, lineterminator="\n"
            )
            affected.append(flagged_files(details, pd.DataFrame(rows)))
            if index % args.progress_every == 0 or index == len(paths):
                print(f"Checked {index}/{len(paths)}", flush=True)

    summary = pd.DataFrame(summaries)
    summary.to_csv(args.qc_dir / "coordinate_file_summary.csv", index=False, lineterminator="\n")
    nonempty = [report for report in affected if not report.empty]
    files = pd.concat(nonempty, ignore_index=True) if nonempty else affected[0]
    files.to_csv(args.qc_dir / "out_of_frame_files.csv", index=False, lineterminator="\n")
    lines = [
        "# Files with out-of-frame landmarks", "",
        (f"Checked all {len(paths):,} raw CSV files. Found {len(files):,} affected files "
         f"and {int(files['flagged_frames'].sum()):,} affected frames."), "",
        "Bounds: x < 0 or x > FrameWidth; y < 0 or y > FrameHeight. These are review diagnostics.", "",
        "| Raw CSV | Flagged frames | 68-point cells | Mesh x/y cells | Maximum excess (px) |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in files.itertuples(index=False):
        lines.append(f"| {row.relative_csv_path} | {row.flagged_frames} | {row.landmark_68_cells} | {row.mesh_xy_cells} | {row.max_excess_pixels:.3f} |")
    invalid = int(summary["invalid_cells"].sum())
    lines.extend(["", f"Invalid coordinate cells (excluded from bounds comparisons): {invalid:,}."])
    (args.qc_dir / "out_of_frame_files.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(lines[2])
    print(f"Invalid coordinate cells: {invalid}")
    # An out-of-frame value alone does not fail the check; invalid data does.
    return 1 if invalid else 0


if __name__ == "__main__":
    raise SystemExit(main())
