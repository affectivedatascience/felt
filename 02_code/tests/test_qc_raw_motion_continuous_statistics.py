from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tools.qc_raw_motion_continuous_statistics import (
    ACTION_UNITS,
    BLENDSHAPES,
    CONTINUOUS_COLUMNS,
    EMOTIONS,
    build_reports,
)


def test_expected_continuous_schema_has_82_unique_columns() -> None:
    assert len(ACTION_UNITS) == 20
    assert len(EMOTIONS) == 7
    assert len(BLENDSHAPES) == 52
    assert len(CONTINUOUS_COLUMNS) == 82
    assert len(set(CONTINUOUS_COLUMNS)) == 82


def test_build_reports_returns_requested_scopes_and_counts() -> None:
    data = pd.DataFrame(
        {column: [0.0, 0.5, 1.0] for column in CONTINUOUS_COLUMNS}
    )
    data.insert(0, "vocal_channel", ["speech", "speech", "song"])
    data.insert(0, "actor", ["Actor_01", "Actor_01", "Actor_02"])
    data.loc[0, "FaceScore"] = np.nan
    data.loc[1, "AU01"] = np.inf
    data.loc[2, "Happy"] = 1.1

    statistics, ranges = build_reports(data)

    assert set(statistics["scope"]) == {"overall", "actor", "vocal_channel"}
    overall_face = statistics.query("scope == 'overall' and metric == 'FaceScore'").iloc[0]
    assert overall_face["n_rows"] == 3
    assert overall_face["n_finite"] == 2
    assert overall_face["n_missing"] == 1
    overall_au = statistics.query("scope == 'overall' and metric == 'AU01'").iloc[0]
    assert overall_au["n_infinite"] == 1
    overall_happy = ranges.query("scope == 'overall' and metric == 'Happy'").iloc[0]
    assert overall_happy["out_of_range_count"] == 1
