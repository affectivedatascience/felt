from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tools.qc_out_of_frame_coordinates import (
    FAMILIES,
    check_coordinates,
    flagged_files,
    main,
)
from tools.qc_summarize_raw_extraction import summarize_coordinates


def sample() -> pd.DataFrame:
    values = {column: [0.0, 10.0, 20.0] for cols in FAMILIES.values() for column in cols}
    return pd.DataFrame({
        **values, "frame": [0, 1, 2], "approx_time": ["00:00"] * 3,
        "FrameWidth": [100, 200, 300], "FrameHeight": [50, 60, 70],
        "mesh_z_0": [-1000, 1000, np.inf],
    })


def test_bounds_use_each_rows_dimensions_and_exclude_mesh_z() -> None:
    frame = sample()
    frame["x_0"] = [100, 201, 300]
    frame["y_0"] = [50, -2, 70]
    frame["mesh_y_0"] = [50, 65, 70]
    rows, details = check_coordinates(frame, "speech/Actor_01/a.csv")
    assert [row["flagged_cells"] for row in rows] == [2, 1]
    assert [row["flagged_frames"] for row in rows] == [1, 1]
    assert set(details["column"]) == {"x_0", "y_0", "mesh_y_0"}
    assert sorted(details["excess_pixels"]) == [1, 2, 5]
    files = flagged_files(details, pd.DataFrame(rows))
    assert files.iloc[0]["flagged_frames"] == 1  # Deduplicate across both families.
    assert files.iloc[0]["max_excess_pixels"] == 5


def test_invalid_coordinates_are_separate_from_finite_bounds_violations() -> None:
    frame = sample()
    frame["x_0"] = [np.nan, np.inf, -np.inf]
    frame["mesh_y_0"] = ["bad", 60, 70]
    rows, details = check_coordinates(frame, "speech/Actor_01/a.csv")
    assert [row["invalid_cells"] for row in rows] == [3, 1]
    assert details.empty
    assert flagged_files(details, pd.DataFrame(rows)).empty
    counts = summarize_coordinates(pd.DataFrame(rows))
    invalid = [row for row in counts if row["metric"].endswith("invalid_coordinates")]
    assert all(row["status"] == "fail" and row["metric_class"] == "gate" for row in invalid)


def test_missing_columns_and_invalid_dimensions_cannot_pass() -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        check_coordinates(sample().drop(columns="mesh_x_477"), "a.csv")
    for dimension in [0, -1, np.nan, np.inf, "bad"]:
        frame = sample()
        frame["FrameWidth"] = dimension
        with pytest.raises(ValueError, match="finite and positive"):
            check_coordinates(frame, "a.csv")


def test_summary_includes_clean_actors_and_keeps_out_of_frame_non_gating() -> None:
    frame = sample()
    frame.loc[0, "y_0"] = 51
    rows, _ = check_coordinates(frame, "speech/Actor_01/a.csv")
    clean_rows, _ = check_coordinates(sample(), "song/Actor_02/b.csv")
    counts = summarize_coordinates(pd.DataFrame(rows + clean_rows))
    flagged = [row for row in counts if row["count"]]
    assert all(row["metric_class"] == "diagnostic" and row["status"] == "observe" for row in flagged)
    assert {row["unit"] for row in flagged} == {"cells", "frames", "files"}
    assert all(row["count"] == 0 for row in counts if row["group"] == "Actor_02")


def test_empty_csv_has_zero_counts_and_stable_detail_headers() -> None:
    rows, details = check_coordinates(sample().iloc[:0], "a.csv")
    assert all(row["cells"] == row["flagged_frames"] == 0 for row in rows)
    assert "excess_pixels" in details.columns


def test_command_writes_reproducible_reports_without_failing_on_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = tmp_path / "input" / "speech" / "Actor_01"
    inputs.mkdir(parents=True)
    frame = sample()
    frame.loc[1, "mesh_x_0"] = 205
    frame.to_csv(inputs / "a.csv", index=False)
    sample().to_csv(inputs / "b.csv", index=False)
    output = tmp_path / "reports"
    monkeypatch.setattr(sys, "argv", [
        "qc_out_of_frame_coordinates", "--csv-root", str(tmp_path / "input"),
        "--qc-dir", str(output),
    ])
    assert main() == 0
    reports = {path.name: path.read_bytes() for path in output.iterdir()}
    assert main() == 0
    assert reports == {path.name: path.read_bytes() for path in output.iterdir()}
    counts = pd.read_csv(output / "coordinate_file_summary.csv")
    assert len(counts) == 4  # Both families for affected and clean files.
    affected = pd.read_csv(output / "out_of_frame_files.csv")
    assert affected["relative_csv_path"].tolist() == ["speech/Actor_01/a.csv"]
    assert affected.iloc[0]["max_excess_pixels"] == 5
    assert "2 raw CSV files. Found 1 affected files and 1 affected frames" in (
        output / "out_of_frame_files.md"
    ).read_text()
