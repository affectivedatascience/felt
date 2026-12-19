"""Summarize continuous raw-motion values for the full FELT corpus.

The script reads only the requested continuous columns from each raw CSV and
writes deterministic, frame-weighted statistics for the full corpus, each
actor, and the speech/song vocal channels. Bounded-score range checks are
written separately so they can feed the raw-extraction QC gate.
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

from utils.felt_paths import OUTPUT_DIR, RAW_MOTION_DIR, parse_ravdess_stem

ACTION_UNITS = [
    "AU01", "AU02", "AU04", "AU05", "AU06", "AU07", "AU09", "AU10",
    "AU11", "AU12", "AU14", "AU15", "AU17", "AU20", "AU23", "AU24",
    "AU25", "AU26", "AU28", "AU43",
]
EMOTIONS = ["Neutral", "Happy", "Sad", "Surprise", "Fear", "Disgust", "Anger"]
BLENDSHAPES = [
    "_neutral",
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft",
    "browOuterUpRight", "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen",
    "jawRight", "mouthClose", "mouthDimpleLeft", "mouthDimpleRight",
    "mouthFrownLeft", "mouthFrownRight", "mouthFunnel", "mouthLeft",
    "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft",
    "mouthPressRight", "mouthPucker", "mouthRight", "mouthRollLower",
    "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft",
    "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight",
]

METRIC_GROUPS = {
    "FaceScore": "face_score",
    **{column: "action_unit" for column in ACTION_UNITS},
    **{column: "emotion" for column in EMOTIONS},
    "valence": "affect",
    "arousal": "affect",
    **{column: "blendshape" for column in BLENDSHAPES},
}
CONTINUOUS_COLUMNS = list(METRIC_GROUPS)
BOUNDED_COLUMNS = {"FaceScore", *ACTION_UNITS, *EMOTIONS, *BLENDSHAPES}
DEFAULT_QC_DIR = OUTPUT_DIR / "qc" / "raw_motion_report"
STAT_COLUMNS = [
    "n_rows", "n_finite", "n_missing", "n_infinite", "mean", "sd", "min",
    "p01", "p05", "p25", "median", "p75", "p95", "p99", "max",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-root", type=Path, default=RAW_MOTION_DIR)
    parser.add_argument("--qc-dir", type=Path, default=DEFAULT_QC_DIR)
    parser.add_argument("--limit", type=int, help="Process only the first N CSVs.")
    parser.add_argument("--progress-every", type=int, default=100)
    return parser.parse_args()


def identify_file(path: Path, csv_root: Path) -> tuple[str, str]:
    """Return normalized actor and vocal-channel labels for a raw CSV."""
    relative = path.relative_to(csv_root)
    code = parse_ravdess_stem(path.stem)
    actor = f"Actor_{code.actor:02}"
    vocal_channel = relative.parts[0].lower() if len(relative.parts) > 1 else ""
    if vocal_channel not in {"speech", "song"}:
        vocal_channel = {"01": "speech", "02": "song"}.get(
            code.vocal_channel, vocal_channel
        )
    return actor, vocal_channel


def summarize_values(
    values: pd.DataFrame,
    *,
    scope: str,
    group: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return descriptive statistics and bounded-score checks for one scope."""
    numeric = values[CONTINUOUS_COLUMNS].apply(pd.to_numeric, errors="coerce")
    array = numeric.to_numpy(dtype=np.float64, copy=False)
    infinite = np.isinf(array)
    missing = np.isnan(array)
    finite = numeric.mask(~np.isfinite(array))
    description = finite.describe(
        percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
    ).T

    stats = pd.DataFrame(
        {
            "scope": scope,
            "group": group,
            "metric_group": [METRIC_GROUPS[column] for column in description.index],
            "metric": description.index,
            "n_rows": len(values),
            "n_finite": description["count"].astype("int64").to_numpy(),
            "n_missing": missing.sum(axis=0),
            "n_infinite": infinite.sum(axis=0),
            "mean": description["mean"].to_numpy(),
            "sd": description["std"].to_numpy(),
            "min": description["min"].to_numpy(),
            "p01": description["1%"].to_numpy(),
            "p05": description["5%"].to_numpy(),
            "p25": description["25%"].to_numpy(),
            "median": description["50%"].to_numpy(),
            "p75": description["75%"].to_numpy(),
            "p95": description["95%"].to_numpy(),
            "p99": description["99%"].to_numpy(),
            "max": description["max"].to_numpy(),
        }
    )

    range_rows = []
    for column in CONTINUOUS_COLUMNS:
        if column not in BOUNDED_COLUMNS:
            continue
        series = finite[column]
        below = int((series < 0).sum())
        above = int((series > 1).sum())
        range_rows.append(
            {
                "scope": scope,
                "group": group,
                "metric_group": METRIC_GROUPS[column],
                "metric": column,
                "expected_min": 0.0,
                "expected_max": 1.0,
                "below_min_count": below,
                "above_max_count": above,
                "out_of_range_count": below + above,
            }
        )
    return stats, pd.DataFrame(range_rows)


def build_reports(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build all requested full-set, actor, and vocal-channel summaries."""
    statistics: list[pd.DataFrame] = []
    ranges: list[pd.DataFrame] = []

    def append_scope(frame: pd.DataFrame, scope: str, group: str) -> None:
        stats, checks = summarize_values(frame, scope=scope, group=group)
        statistics.append(stats)
        ranges.append(checks)

    append_scope(data, "overall", "all")
    for actor, frame in data.groupby("actor", sort=True):
        append_scope(frame, "actor", str(actor))
    for vocal_channel, frame in data.groupby("vocal_channel", sort=True):
        append_scope(frame, "vocal_channel", str(vocal_channel))

    return (
        pd.concat(statistics, ignore_index=True),
        pd.concat(ranges, ignore_index=True),
    )


def main() -> int:
    args = parse_args()
    if not args.csv_root.is_dir():
        print(f"CSV root does not exist: {args.csv_root}", file=sys.stderr)
        return 2
    if args.limit is not None and args.limit < 1:
        print("--limit must be at least 1", file=sys.stderr)
        return 2
    if args.progress_every < 1:
        print("--progress-every must be at least 1", file=sys.stderr)
        return 2

    paths = sorted(args.csv_root.rglob("*.csv"))
    if args.limit is not None:
        paths = paths[: args.limit]
    if not paths:
        print(f"No CSV files found under: {args.csv_root}", file=sys.stderr)
        return 2

    frames: list[pd.DataFrame] = []
    errors: list[dict[str, str]] = []
    for index, path in enumerate(paths, start=1):
        try:
            header = pd.read_csv(path, nrows=0).columns
            missing_columns = sorted(set(CONTINUOUS_COLUMNS) - set(header))
            if missing_columns:
                raise ValueError(f"missing columns: {';'.join(missing_columns)}")
            frame = pd.read_csv(path, usecols=CONTINUOUS_COLUMNS)
            actor, vocal_channel = identify_file(path, args.csv_root)
            frame.insert(0, "vocal_channel", vocal_channel)
            frame.insert(0, "actor", actor)
            frames.append(frame)
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            errors.append(
                {
                    "relative_csv_path": str(path.relative_to(args.csv_root)),
                    "error": str(exc),
                }
            )
        if index % args.progress_every == 0 or index == len(paths):
            print(f"Processed {index}/{len(paths)}")

    args.qc_dir.mkdir(parents=True, exist_ok=True)
    error_path = args.qc_dir / "continuous_statistics_errors.csv"
    pd.DataFrame(errors, columns=["relative_csv_path", "error"]).to_csv(
        error_path, index=False, lineterminator="\n"
    )
    if not frames:
        print("No readable CSVs contained the required continuous columns.", file=sys.stderr)
        return 1

    data = pd.concat(frames, ignore_index=True)
    statistics, ranges = build_reports(data)
    statistics.to_csv(
        args.qc_dir / "continuous_value_statistics.csv",
        index=False,
        float_format="%.10g",
        lineterminator="\n",
    )
    ranges.to_csv(
        args.qc_dir / "continuous_value_range_checks.csv",
        index=False,
        float_format="%.10g",
        lineterminator="\n",
    )

    print(f"Files summarized: {len(frames)}")
    print(f"Frame rows summarized: {len(data)}")
    print(f"Continuous measures: {len(CONTINUOUS_COLUMNS)}")
    print(f"Read/schema errors: {len(errors)}")
    print(f"Outputs written to: {args.qc_dir}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
