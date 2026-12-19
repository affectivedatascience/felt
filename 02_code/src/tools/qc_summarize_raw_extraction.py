"""Reduce detailed raw-extraction QC reports to count-only gate tables.

The output always includes the overall counts and actor-level counts. True
acceptance checks are labelled ``gate``; known useful observations that do not
invalidate extraction are labelled ``diagnostic``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from utils.felt_paths import OUTPUT_DIR

DEFAULT_QC_DIR = OUTPUT_DIR / "qc" / "raw_motion_report"
DEFAULT_INTEGRITY_REPORT = (
    OUTPUT_DIR / "qc" / "pyfeat_v2_post_correction" /
    "extraction_integrity_file_summary.csv"
)
DEFAULT_FRAME_REPORT = OUTPUT_DIR / "qc" / "pyfeat_v2_pre_correction" / "frame_count.csv"
DEFAULT_INPUT_MANIFEST = OUTPUT_DIR / "qc" / "ravdess_input_manifest.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--integrity-report", type=Path, default=DEFAULT_INTEGRITY_REPORT)
    parser.add_argument("--frame-report", type=Path, default=DEFAULT_FRAME_REPORT)
    parser.add_argument("--input-manifest", type=Path, default=DEFAULT_INPUT_MANIFEST)
    parser.add_argument(
        "--range-report",
        type=Path,
        default=DEFAULT_QC_DIR / "continuous_value_range_checks.csv",
    )
    parser.add_argument("--qc-dir", type=Path, default=DEFAULT_QC_DIR)
    parser.add_argument(
        "--coordinate-report", type=Path,
        help="coordinate_file_summary.csv from qc_out_of_frame_coordinates.py.",
    )
    return parser.parse_args()


def as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.casefold().eq("true")


def actor_from_path(series: pd.Series) -> pd.Series:
    return series.astype(str).str.extract(r"(Actor_\d{2})", expand=False).fillna("unknown")


def has_issue(frame: pd.DataFrame, issue: str) -> pd.Series:
    return frame["status"].fillna("").astype(str).str.split(";").map(
        lambda values: issue in values
    )


def metric_definitions() -> list[tuple[str, str, str, Callable[[pd.DataFrame], int]]]:
    """Return metric name, unit, class, and count calculation."""
    return [
        ("schema_mismatch", "files", "gate", lambda x: int((~as_bool(x["schema_matches_reference"])).sum())),
        ("missing_required_columns", "files", "gate", lambda x: int((pd.to_numeric(x["missing_required_column_count"], errors="coerce").fillna(0) > 0).sum())),
        ("missing_values", "files", "gate", lambda x: int((pd.to_numeric(x["missing_cells"], errors="coerce").fillna(0) > 0).sum())),
        ("missing_values", "cells", "gate", lambda x: int(pd.to_numeric(x["missing_cells"], errors="coerce").fillna(0).sum())),
        ("infinite_values", "files", "gate", lambda x: int((pd.to_numeric(x["infinite_cells"], errors="coerce").fillna(0) > 0).sum())),
        ("infinite_values", "cells", "gate", lambda x: int(pd.to_numeric(x["infinite_cells"], errors="coerce").fillna(0).sum())),
        ("frame_sequence_failure", "files", "gate", lambda x: int((~as_bool(x["frame_sequence_ok"])).sum())),
        ("saved_index_sequence_failure", "files", "gate", lambda x: int((~as_bool(x["saved_index_sequence_ok"])).sum())),
        ("duplicate_frames", "files", "gate", lambda x: int((pd.to_numeric(x["duplicate_frame_rows"], errors="coerce").fillna(0) > 0).sum())),
        ("duplicate_frames", "rows", "gate", lambda x: int(pd.to_numeric(x["duplicate_frame_rows"], errors="coerce").fillna(0).sum())),
        ("input_stem_mismatch", "files", "gate", lambda x: int((~as_bool(x["input_stem_match"])).sum())),
        ("input_path_missing", "files", "gate", lambda x: int((~as_bool(x["input_paths_exist"])).sum())),
        ("nonportable_input_reference", "files", "gate", lambda x: int((~as_bool(x["input_references_portable"])).sum())),
        ("face_score_out_of_range", "files", "gate", lambda x: int(has_issue(x, "face_score_range").sum())),
        ("nonpositive_face_box", "files", "gate", lambda x: int((~as_bool(x["facebox_positive"])).sum())),
        ("unexpected_frame_dimensions", "files", "gate", lambda x: int((~as_bool(x["frame_dimensions_expected"])).sum())),
        ("face_score_below_threshold", "files", "diagnostic", lambda x: int((pd.to_numeric(x["face_scores_below_threshold"], errors="coerce").fillna(0) > 0).sum())),
        ("face_score_below_threshold", "rows", "diagnostic", lambda x: int(pd.to_numeric(x["face_scores_below_threshold"], errors="coerce").fillna(0).sum())),
        ("identity_label_fragmentation", "files", "diagnostic", lambda x: int((pd.to_numeric(x["identity_count"], errors="coerce").fillna(0) > 1).sum())),
    ]


def summarize_integrity(frame: pd.DataFrame) -> list[dict[str, object]]:
    frame = frame.copy()
    frame["actor"] = actor_from_path(frame["relative_csv_path"])
    rows: list[dict[str, object]] = []
    scopes = [("overall", "all", frame)] + [
        ("actor", actor, group) for actor, group in frame.groupby("actor", sort=True)
    ]
    for scope, group, subset in scopes:
        for metric, unit, metric_class, calculate in metric_definitions():
            count = calculate(subset)
            rows.append(
                {
                    "scope": scope,
                    "group": group,
                    "metric_class": metric_class,
                    "metric": metric,
                    "unit": unit,
                    "count": count,
                    "status": "fail" if metric_class == "gate" and count else (
                        "observe" if metric_class == "diagnostic" and count else "pass"
                    ),
                }
            )
    return rows


def summarize_source_coverage(
    integrity: pd.DataFrame, input_manifest: pd.DataFrame
) -> list[dict[str, object]]:
    """Count expected inputs without CSVs and unexpected raw CSVs."""
    selected = input_manifest.loc[as_bool(input_manifest["selected_for_felt"])].copy()
    selected["actor_name"] = pd.to_numeric(selected["actor"]).map(
        lambda value: f"Actor_{int(value):02}"
    )
    selected["expected_csv"] = selected.apply(
        lambda row: (
            f"{str(row['vocal_channel']).lower()}/{row['actor_name']}/"
            f"{Path(str(row['relative_path'])).stem}.csv"
        ),
        axis=1,
    )
    actual = integrity.copy()
    actual["normalized_path"] = actual["relative_csv_path"].astype(str).str.replace(
        "\\", "/", regex=False
    )
    actual["actor"] = actor_from_path(actual["normalized_path"])

    rows: list[dict[str, object]] = []
    actor_names = sorted(set(selected["actor_name"]) | set(actual["actor"]))
    scopes: list[tuple[str, str, set[str], set[str]]] = [
        (
            "overall",
            "all",
            set(selected["expected_csv"]),
            set(actual["normalized_path"]),
        )
    ]
    for actor in actor_names:
        scopes.append(
            (
                "actor",
                actor,
                set(selected.loc[selected["actor_name"].eq(actor), "expected_csv"]),
                set(actual.loc[actual["actor"].eq(actor), "normalized_path"]),
            )
        )
    for scope, group, expected, observed in scopes:
        for metric, count in (
            ("missing_expected_raw_csv", len(expected - observed)),
            ("unexpected_raw_csv", len(observed - expected)),
        ):
            rows.append(
                {
                    "scope": scope,
                    "group": group,
                    "metric_class": "gate",
                    "metric": metric,
                    "unit": "files",
                    "count": count,
                    "status": "fail" if count else "pass",
                }
            )
    return rows


def summarize_frames(frame: pd.DataFrame) -> list[dict[str, object]]:
    frame = frame.copy()
    frame["actor"] = actor_from_path(frame["relative_csv_path"])
    definitions: list[tuple[str, str, str, Callable[[pd.DataFrame], int]]] = [
        ("csv_video_frame_count_mismatch", "files", "gate", lambda x: int((pd.to_numeric(x["delta_csv_minus_video"], errors="coerce").fillna(0) != 0).sum())),
        ("invalid_frame_values", "rows", "gate", lambda x: int(pd.to_numeric(x["csv_invalid_frame_values"], errors="coerce").fillna(0).sum())),
        ("nonmonotonic_frame_steps", "steps", "gate", lambda x: int(pd.to_numeric(x["csv_non_monotonic_steps"], errors="coerce").fillna(0).sum())),
        ("missing_frame_gaps", "frames", "gate", lambda x: int(pd.to_numeric(x["csv_missing_frame_gaps"], errors="coerce").fillna(0).sum())),
        ("unmatched_or_unreadable_video", "files", "gate", lambda x: int(x["status"].isin(["missing_video", "ambiguous_video", "ffprobe_error", "no_video_frame_count"]).sum())),
        ("metadata_decoded_frame_disagreement", "files", "diagnostic", lambda x: int((pd.to_numeric(x["delta_metadata_minus_decoded"], errors="coerce").fillna(0) != 0).sum())),
    ]
    rows: list[dict[str, object]] = []
    scopes = [("overall", "all", frame)] + [
        ("actor", actor, group) for actor, group in frame.groupby("actor", sort=True)
    ]
    for scope, group, subset in scopes:
        for metric, unit, metric_class, calculate in definitions:
            count = calculate(subset)
            rows.append(
                {
                    "scope": scope,
                    "group": group,
                    "metric_class": metric_class,
                    "metric": metric,
                    "unit": unit,
                    "count": count,
                    "status": "fail" if metric_class == "gate" and count else (
                        "observe" if metric_class == "diagnostic" and count else "pass"
                    ),
                }
            )
    return rows


def summarize_ranges(frame: pd.DataFrame) -> list[dict[str, object]]:
    overall = frame.loc[frame["scope"].eq("overall")]
    actors = frame.loc[frame["scope"].eq("actor")]
    selected = pd.concat([overall, actors], ignore_index=True)
    selected["out_of_range_count"] = pd.to_numeric(
        selected["out_of_range_count"], errors="coerce"
    ).fillna(0)
    rows: list[dict[str, object]] = []
    for (scope, group), subset in selected.groupby(["scope", "group"], sort=True):
        count = int(subset["out_of_range_count"].sum())
        rows.append(
            {
                "scope": scope,
                "group": group,
                "metric_class": "gate",
                "metric": "bounded_continuous_values_out_of_range",
                "unit": "cells",
                "count": count,
                "status": "fail" if count else "pass",
            }
        )
    return rows


def summarize_coordinates(frame: pd.DataFrame) -> list[dict[str, object]]:
    """Count coordinate diagnostics overall and by actor, including clean files."""
    frame = frame.copy()
    frame["actor"] = actor_from_path(frame["relative_csv_path"])
    rows = []
    scopes = [("overall", "all", frame)] + [
        ("actor", actor, group) for actor, group in frame.groupby("actor", sort=True)
    ]
    families = {"68-point landmarks": "landmark_68", "Face mesh x/y": "mesh_xy"}
    for scope, group, subset in scopes:
        for family, prefix in families.items():
            selected = subset.loc[subset["family"].eq(family)]
            for metric, unit, count in [
                (f"{prefix}_out_of_frame", "cells", int(selected["flagged_cells"].sum())),
                (f"{prefix}_out_of_frame", "frames", int(selected["flagged_frames"].sum())),
                (f"{prefix}_out_of_frame", "files", int((selected["flagged_cells"] > 0).sum())),
                (f"{prefix}_invalid_coordinates", "cells", int(selected["invalid_cells"].sum())),
            ]:
                is_invalid = metric.endswith("invalid_coordinates")
                rows.append({
                    "scope": scope, "group": group,
                    "metric_class": "gate" if is_invalid else "diagnostic",
                    "metric": metric, "unit": unit, "count": count,
                    "status": ("fail" if is_invalid else "observe") if count else "pass",
                })
    return rows


def main() -> int:
    args = parse_args()
    missing = [
        path
        for path in (
            args.integrity_report,
            args.frame_report,
            args.input_manifest,
            args.range_report,
            *([args.coordinate_report] if args.coordinate_report else []),
        )
        if not path.is_file()
    ]
    if missing:
        for path in missing:
            print(f"Required report does not exist: {path}", file=sys.stderr)
        return 2

    integrity = pd.read_csv(args.integrity_report, low_memory=False)
    frames = pd.read_csv(args.frame_report, low_memory=False)
    input_manifest = pd.read_csv(args.input_manifest, low_memory=False)
    ranges = pd.read_csv(args.range_report, low_memory=False)
    rows = summarize_integrity(integrity)
    rows.extend(summarize_source_coverage(integrity, input_manifest))
    rows.extend(summarize_frames(frames))
    rows.extend(summarize_ranges(ranges))
    if args.coordinate_report:
        rows.extend(summarize_coordinates(pd.read_csv(args.coordinate_report)))
    result = pd.DataFrame(rows).sort_values(
        ["scope", "group", "metric_class", "metric", "unit"], kind="stable"
    )

    args.qc_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(
        args.qc_dir / "raw_extraction_qc_counts.csv", index=False, lineterminator="\n"
    )
    failures = result.loc[result["status"].eq("fail")]
    failures.to_csv(
        args.qc_dir / "raw_extraction_failures.csv", index=False, lineterminator="\n"
    )

    overall = result.loc[result["scope"].eq("overall")]
    print("Raw-extraction QC counts (overall):")
    for row in overall.itertuples(index=False):
        print(f"  {row.metric} [{row.unit}, {row.metric_class}]: {row.count}")
    print(f"Gate failures: {int((overall['status'] == 'fail').sum())}")
    print(f"Outputs written to: {args.qc_dir}")
    return 1 if not failures.empty else 0


if __name__ == "__main__":
    raise SystemExit(main())
