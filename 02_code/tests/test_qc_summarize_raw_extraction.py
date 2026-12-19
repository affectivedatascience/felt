from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tools.qc_summarize_raw_extraction import (
    summarize_frames,
    summarize_integrity,
    summarize_source_coverage,
)


def metric_count(rows: list[dict[str, object]], metric: str, unit: str) -> int:
    matches = [
        row for row in rows
        if row["scope"] == "overall" and row["metric"] == metric and row["unit"] == unit
    ]
    assert len(matches) == 1
    return int(matches[0]["count"])


def test_integrity_summary_counts_overall_and_actor_failures() -> None:
    frame = pd.DataFrame(
        {
            "relative_csv_path": [
                "speech/Actor_01/a.csv", "song/Actor_02/b.csv"
            ],
            "status": ["missing_values;identity_unexpected", "ok"],
            "schema_matches_reference": [True, True],
            "missing_required_column_count": [0, 0],
            "missing_cells": [2, 0],
            "infinite_cells": [0, 0],
            "frame_sequence_ok": [True, True],
            "saved_index_sequence_ok": [True, True],
            "duplicate_frame_rows": [0, 0],
            "input_stem_match": [True, True],
            "input_paths_exist": [True, True],
            "input_references_portable": [True, True],
            "facebox_positive": [True, True],
            "frame_dimensions_expected": [True, True],
            "face_scores_below_threshold": [0, 0],
            "identity_count": [2, 1],
        }
    )

    rows = summarize_integrity(frame)

    assert metric_count(rows, "missing_values", "cells") == 2
    assert metric_count(rows, "identity_label_fragmentation", "files") == 1
    assert {row["group"] for row in rows if row["scope"] == "actor"} == {
        "Actor_01", "Actor_02"
    }


def test_frame_summary_keeps_container_disagreement_diagnostic() -> None:
    frame = pd.DataFrame(
        {
            "relative_csv_path": ["speech/Actor_01/a.csv"],
            "status": ["video_frame_count_disagreement"],
            "delta_csv_minus_video": [0],
            "csv_invalid_frame_values": [0],
            "csv_non_monotonic_steps": [0],
            "csv_missing_frame_gaps": [0],
            "delta_metadata_minus_decoded": [1],
        }
    )

    rows = summarize_frames(frame)

    assert metric_count(rows, "csv_video_frame_count_mismatch", "files") == 0
    assert metric_count(rows, "metadata_decoded_frame_disagreement", "files") == 1
    diagnostic = next(
        row for row in rows
        if row["scope"] == "overall"
        and row["metric"] == "metadata_decoded_frame_disagreement"
    )
    assert diagnostic["metric_class"] == "diagnostic"
    assert diagnostic["status"] == "observe"


def test_source_coverage_counts_missing_and_unexpected_files() -> None:
    integrity = pd.DataFrame(
        {
            "relative_csv_path": [
                "speech/Actor_01/01-01-01-01-01-01-01.csv",
                "song/Actor_02/unexpected.csv",
            ]
        }
    )
    manifest = pd.DataFrame(
        {
            "relative_path": [
                "Actor_01/01-01-01-01-01-01-01.mp4",
                "Actor_02/01-02-01-01-01-01-02.mp4",
            ],
            "vocal_channel": ["speech", "song"],
            "actor": [1, 2],
            "selected_for_felt": [True, True],
        }
    )

    rows = summarize_source_coverage(integrity, manifest)

    assert metric_count(rows, "missing_expected_raw_csv", "files") == 1
    assert metric_count(rows, "unexpected_raw_csv", "files") == 1
